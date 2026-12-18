import os
import re
import stat
from collections.abc import Iterator, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Annotated, BinaryIO, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from mini_agent.context.compactor import HistoryError, sanitize_history
from mini_agent.observability.logger import SecretMasker
from mini_agent.schema.message import Message, TextBlock, ToolResultBlock, ToolUseBlock

_CANCELLED = "Cancelled by user before execution."


class SessionError(Exception):
    """The saved session could not be safely read or updated."""


def cancelled_result(call: ToolUseBlock, *, content: str = _CANCELLED) -> ToolResultBlock:
    return ToolResultBlock(
        call_id=call.call_id, name=call.name, status="cancelled", is_error=True,
        content=content,
    )


def result_message(assistant: Message, results: Sequence[ToolResultBlock]) -> Message:
    return Message(
        id=f"{assistant.id}-results", role="user", blocks=list(results), timestamp=assistant.timestamp,
    )


class _MessageEntry(BaseModel):
    type: Literal["message"] = "message"
    message: Message


class _ResultEntry(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    result: ToolResultBlock


class _TurnEnd(BaseModel):
    type: Literal["turn_end"] = "turn_end"


_Entry = _MessageEntry | _ResultEntry | _TurnEnd
_ENTRY = TypeAdapter(Annotated[_Entry, Field(discriminator="type")])


def _lock(file: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        from fcntl import LOCK_EX, LOCK_NB, flock

        flock(file.fileno(), LOCK_EX | LOCK_NB)


class SessionJournal:
    """Append and fsync one event at a time while holding the session file lock."""

    def __init__(self, directory: Path, session_id: str | None = None, *, masker: SecretMasker | None = None):
        self.id = uuid4().hex if session_id is None else session_id
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.id):
            raise SessionError("Invalid session ID.")
        self.masker = masker if masker is not None else SecretMasker()
        path = directory / f"{self.id}.jsonl"
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        if session_id is None:
            flags |= os.O_CREAT | os.O_EXCL
        try:
            if session_id is None:
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if path.is_symlink():
                raise SessionError("Session files must be regular files.")
            self._file = os.fdopen(os.open(path, flags, 0o600), "r+b")
        except FileNotFoundError:
            raise SessionError("Session file was not found.") from None
        except OSError:
            raise SessionError("Could not open the session file.") from None
        try:
            if not stat.S_ISREG(os.fstat(self._file.fileno()).st_mode):
                raise SessionError("Session files must be regular files.")
            _lock(self._file)
            self.history = [] if session_id is None else reconcile_session(self)
        except BaseException as error:
            with suppress(OSError):
                self._file.close()
            if isinstance(error, OSError):
                raise SessionError("Could not lock or recover the session file.") from None
            raise

    def __enter__(self) -> "SessionJournal":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._file.close()

    def append_message(self, message: Message) -> None:
        blocks = []
        for block in message.blocks:
            if isinstance(block, TextBlock):
                block = block.model_copy(update={"text": self.masker.mask(block.text)})
            elif isinstance(block, ToolUseBlock):
                block = block.model_copy(update={
                    "raw_arguments": self.masker.mask(block.raw_arguments),
                    "parsed_args": self.masker.mask_record(block.parsed_args),
                })
            blocks.append(block)
        self._append(_MessageEntry(message=message.model_copy(update={"blocks": blocks})))

    def append_result(self, result: ToolResultBlock) -> None:
        masked = result.model_copy(update={"content": self.masker.mask(result.content)})
        self._append(_ResultEntry(result=masked))

    def end_turn(self) -> None:
        self._append(_TurnEnd())

    def _sync(self) -> None:
        self._file.flush()
        os.fsync(self._file.fileno())

    def _append(self, event: _Entry) -> None:
        try:
            self._file.seek(0, os.SEEK_END)
            self._file.write(_ENTRY.dump_json(event) + b"\n")
            self._sync()
        except OSError:
            raise SessionError("Could not save the session event.") from None

    def _entries(self) -> Iterator[_Entry]:
        self._file.seek(0)
        while True:
            start = self._file.tell()
            line = self._file.readline()
            if not line:
                return
            if not line.endswith(b"\n"):
                # A crash can tear the last append. Remove only that fragment before writing again.
                self._file.truncate(start)
                self._sync()
                return
            try:
                yield _ENTRY.validate_json(line)
            except ValidationError:
                raise SessionError("The session contains an invalid complete JSONL record.") from None


def reconcile_session(journal: SessionJournal) -> list[Message]:
    """Replay committed rows and close a turn that was left open by a crash."""
    history: list[Message] = []
    batch: Message | None = None
    expected: list[ToolUseBlock] = []
    results: list[ToolResultBlock] = []
    turn_open = False
    for event in journal._entries():
        if isinstance(event, _ResultEntry):
            result = event.result
            if batch is None or (expected[len(results)].call_id, expected[len(results)].name) != (
                result.call_id, result.name,
            ):
                raise SessionError("The saved tool results do not match their calls.")
            results.append(result)
            if len(results) == len(expected):
                history.append(result_message(batch, results))
                batch = None
            continue
        if batch is not None:
            raise SessionError("The session contains an incomplete tool batch before its final record.")
        if isinstance(event, _TurnEnd):
            turn_open = False
            continue
        message = event.message
        if message.tool_results:
            raise SessionError("A saved tool result must have its own journal event.")
        history.append(message)
        turn_open = message.role != "system" or turn_open
        expected = message.tool_calls
        if expected:
            batch = message
            results = []

    repairs: list[ToolResultBlock] = []
    marker = None
    if batch is not None:
        missing = expected[len(results):]
        # Execution is sequential. Only the first unrecorded call could have run.
        repairs = [cancelled_result(
            missing[0], content="Session interrupted. This call may have started. Check the workspace before retrying.",
        )]
        repairs.extend(cancelled_result(call, content="Session interrupted before execution.") for call in missing[1:])
        history.append(result_message(batch, [*results, *repairs]))
        marker = Message(role="assistant", status="interrupted", blocks=[TextBlock(text=(
            "[session interrupted] The first call with a missing result may have started. "
            "Check the workspace before retrying it."
        ))])
    elif turn_open and history[-1].role == "user":
        marker = Message(
            role="assistant", status="interrupted",
            blocks=[TextBlock(text="[interrupted before the response finished]")],
        )
    if marker is not None:
        history.append(marker)

    try:
        history = list(sanitize_history(history))
    except HistoryError:
        raise SessionError("The saved conversation has an invalid message sequence.") from None
    for result in repairs:
        journal.append_result(result)
    if marker is not None:
        journal.append_message(marker)
    if turn_open:
        journal.end_turn()
    return history
