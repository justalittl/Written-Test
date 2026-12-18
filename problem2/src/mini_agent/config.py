import json
import os
import re
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from dotenv import dotenv_values
from dotenv.parser import parse_stream
from pydantic import AnyHttpUrl, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from mini_agent.agent.loop import DEFAULT_MAX_STEPS
from mini_agent.context.compactor import DEFAULT_CONTEXT_WINDOW
from mini_agent.tools.base import OutputLimits

DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
_PROVIDER_KEYS = {
    "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
}
_API_KEYS = ("MINI_AGENT_API_KEY", *_PROVIDER_KEYS.values())
_PLACEHOLDERS = {"your-api-key-here", "your-anthropic-api-key-here", "your-deepseek-api-key-here"}
_ENV_KEY = re.compile(r"\s*(?:export[^\S\r\n]+)?(?:'[^']+'|[^=\s#]+)[^\S\r\n]*")
_QUOTED_VALUE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"", re.DOTALL)


class ConfigError(Exception):
    """The CLI configuration could not be loaded."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MINI_AGENT_", env_file=".env", env_file_encoding="utf-8", extra="ignore",
    )

    provider: Literal["mock", "openai", "anthropic", "deepseek"] = "mock"
    model: str | None = None
    api_key: SecretStr | None = None
    base_url: AnyHttpUrl | None = None
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1)
    context_window: int = Field(default=DEFAULT_CONTEXT_WINDOW, ge=1)
    max_output_tokens: int = Field(default=4096, ge=1)
    openai_include_usage: bool = True
    timeout: float = Field(default=60, gt=0, allow_inf_nan=False)
    max_retries: int = Field(default=3, ge=0)
    max_tool_output_lines: int = Field(default=OutputLimits.lines, ge=1)
    max_tool_output_bytes: int = Field(default=OutputLimits.bytes, ge=1)
    log_path: Path = Path("logs/mini-agent.jsonl")

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings,
    ):
        # The JSON file supplies defaults for values absent from the environment and .env.
        environment, dotenv, initial = env_settings(), dotenv_settings(), init_settings()
        provider = environment.get("provider", dotenv.get("provider", initial.get("provider")))
        key_name = _PROVIDER_KEYS.get(provider) if isinstance(provider, str) else None
        vendor = {}
        if key_name:
            key = os.environ.get(key_name) or dotenv_settings.env_vars.get(key_name.lower())
            if key and key.strip():
                vendor["api_key"] = key.strip()
                for source in (environment, dotenv, initial):
                    explicit = source.get("api_key")
                    if explicit is None or (isinstance(explicit, str) and not explicit.strip()):
                        source.pop("api_key", None)
        return lambda: environment, lambda: dotenv, lambda: initial, lambda: vendor, file_secret_settings

    @model_validator(mode="after")
    def require_model_credentials(self) -> "Settings":
        if self.provider == "mock":
            return self
        if self.provider == "deepseek":
            if self.model is None:
                self.model = DEEPSEEK_MODEL
            if self.base_url is None:
                self.base_url = AnyHttpUrl(DEEPSEEK_BASE_URL)
        if not self.model or not self.model.strip():
            raise ValueError("Set MINI_AGENT_MODEL to the model name.")
        key_env = _PROVIDER_KEYS[self.provider]
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise ValueError(f"Set MINI_AGENT_API_KEY or {key_env}.")
        return self


def load_settings(config_path: Path | None, *, env_path: Path = Path(".env")) -> Settings:
    data = {}
    if config_path is not None:
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ConfigError("Could not read the JSON configuration file.") from None
        if not isinstance(data, dict):
            raise ConfigError("The JSON configuration file must contain an object.")
        # Only model fields can be set by config. BaseSettings also accepts internal options.
        unknown = data.keys() - Settings.model_fields.keys()
        if unknown:
            raise ConfigError("The JSON configuration file contains an unknown field.")
    try:
        return Settings(_env_file=env_path, **data)
    except ValidationError as error:
        issues = []
        for issue in error.errors(include_input=False, include_url=False):
            field = ".".join(map(str, issue["loc"])) or "configuration"
            detail = issue["msg"] if issue["type"] == "value_error" else issue["type"]
            issues.append(f"{field}: {detail}")
        raise ConfigError("\n".join(issues)) from None
    except (OSError, ValueError, SettingsError):
        raise ConfigError("Could not load settings from .env or the environment.") from None


def model_keys(env_path: Path) -> dict[str, SecretStr]:
    """Snapshot vendor credentials for switching and masking before the first turn."""
    try:
        values = dotenv_values(env_path, encoding="utf-8") if env_path.is_file() else {}
    except (OSError, ValueError):
        raise ConfigError("Could not read the .env file.") from None
    keys = {}
    for provider, variable in _PROVIDER_KEYS.items():
        value = (os.environ.get(variable) or values.get(variable) or "").strip()
        if value and value.lower() not in _PLACEHOLDERS:
            keys[provider] = SecretStr(value)
    return keys


def switched_settings(initial: Settings, keys: dict[str, SecretStr], target: str) -> Settings:
    provider, _, model = target.partition(":")
    if provider not in {"openai", "anthropic"} or not model or any(c.isspace() for c in model):
        raise ConfigError("Usage: /model openai:<model> or /model anthropic:<model>")
    if provider == initial.provider:
        return initial.model_copy(update={"model": model})
    if provider not in keys:
        raise ConfigError(f"Set {_PROVIDER_KEYS[provider]} before switching to {provider}.")
    # Generic key and custom URL belong only to the startup provider.
    return initial.model_copy(update={
        "provider": provider, "model": model, "api_key": keys[provider], "base_url": None,
    })


def needs_deepseek_setup(config_path: Path | None, env_path: Path = Path(".env")) -> bool:
    environment = {name.upper(): value for name, value in os.environ.items()}
    if config_path is not None or environment.get("MINI_AGENT_PROVIDER", "").strip():
        return False
    try:
        file_values = dotenv_values(env_path, encoding="utf-8") if env_path.is_file() else {}
    except (OSError, ValueError):
        raise ConfigError("Could not read the .env file.") from None
    values = {name.upper(): value for name, value in file_values.items()}
    if (values.get("MINI_AGENT_PROVIDER") or "").strip():
        return False
    return not any(
        value.strip() and value.strip().lower() not in _PLACEHOLDERS
        for name in _API_KEYS
        for value in (environment.get(name, ""), values.get(name) or "")
    )


def mask_key_preview(api_key: str) -> str:
    key = api_key.strip()
    if len(key) <= 12 or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return "[REDACTED]"
    return f"{key[:5]}...{key[-4:]}"


def _dotenv_value(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./:-]+", value):
        return value
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _rewrite_env(source: str, updates: dict[str, str | None]) -> str:
    newline = "\r\n" if "\r\n" in source else "\n"
    pieces = ["\ufeff"] if source.startswith("\ufeff") else []
    seen: set[str] = set()
    for binding in parse_stream(StringIO(source.removeprefix("\ufeff"))):
        original = binding.original.string
        key = binding.key.upper() if binding.key else None
        if key is None or key not in updates:
            pieces.append(original)
            continue
        seen.add(key)
        head = _ENV_KEY.match(original)
        assert head is not None
        rest = original[head.end():].removesuffix("\r\n").removesuffix("\n").removesuffix("\r")
        comment = rest if rest.startswith("#") else ""
        if rest.startswith("="):
            value = rest[1:]
            quoted = _QUOTED_VALUE.match(value.lstrip(" \t"))
            if quoted:
                tail = value.lstrip(" \t")[quoted.end():].lstrip(" \t")
                comment = tail if tail.startswith("#") else ""
            else:
                inline = re.search(r"[ \t]+(#[^\r\n]*)$", value)
                comment = inline[1] if inline else ""
        leading = original[:len(original) - len(original.lstrip())]
        replacement = updates[key]
        if replacement is not None:
            suffix = f" {comment}" if comment else ""
            pieces.append(f"{leading}{key}={_dotenv_value(replacement)}{suffix}{newline}")
        elif comment:
            pieces.append(f"{leading}{comment}{newline}")
        else:
            pieces.append(leading)
    for key, value in updates.items():
        if key not in seen and value is not None:
            if pieces and pieces[-1] and not pieces[-1].endswith(("\r", "\n", "\ufeff")):
                pieces.append(newline)
            pieces.append(f"{key}={_dotenv_value(value)}{newline}")
    return "".join(pieces)


def save_deepseek_env(api_key: str, env_path: Path = Path(".env"), model: str | None = None) -> Path:
    api_key = api_key.strip()
    if not api_key or any(char.isspace() or not char.isprintable() for char in api_key) or "${" in api_key:
        raise ConfigError("Enter a valid single-line DeepSeek API key.")
    if model is not None and (not model.strip() or not model.isprintable() or "${" in model):
        raise ConfigError("The DeepSeek model name must be a non-empty single line.")
    name = env_path.name
    templates = {"example", "sample", "template", "dist", "defaults"}
    if (name != ".env" and not name.startswith(".env.")) or templates.intersection(name.lower().split(".")[2:]):
        raise ConfigError("Choose a local .env or .env.* file for the key, outside of the configuration templates.")
    temporary = None
    try:
        if env_path.is_symlink() or (env_path.exists() and not env_path.is_file()):
            raise ConfigError("The .env destination must be a regular file.")
        source = env_path.read_bytes().decode("utf-8") if env_path.exists() else ""
        updates: dict[str, str | None] = {
            "MINI_AGENT_PROVIDER": "deepseek", "MINI_AGENT_BASE_URL": DEEPSEEK_BASE_URL,
            "DEEPSEEK_API_KEY": api_key, "MINI_AGENT_API_KEY": None,
        }
        current = dotenv_values(stream=StringIO(source.removeprefix("\ufeff")), interpolate=False)
        current_model = {key.upper(): value for key, value in current.items()}.get("MINI_AGENT_MODEL")
        if model is not None or not (current_model or "").strip():
            updates["MINI_AGENT_MODEL"] = model.strip() if model is not None else DEEPSEEK_MODEL
        with NamedTemporaryFile(
            dir=env_path.parent, prefix=".env.", mode="w", encoding="utf-8", newline="", delete=False,
        ) as file:
            temporary = Path(file.name)
            os.chmod(temporary, 0o600)
            file.write(_rewrite_env(source, updates))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, env_path)
    except (OSError, ValueError):
        raise ConfigError("Could not safely save the DeepSeek key to the .env file.") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return env_path
