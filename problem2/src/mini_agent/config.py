import json
import os
from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from mini_agent.agent.loop import DEFAULT_MAX_STEPS
from mini_agent.context.compactor import DEFAULT_CONTEXT_WINDOW
from mini_agent.tools.base import OutputLimits


class ConfigError(Exception):
    """The CLI configuration could not be loaded."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MINI_AGENT_", env_file=".env", env_file_encoding="utf-8", extra="ignore",
    )

    provider: Literal["mock", "openai", "anthropic"] = "mock"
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
        return env_settings, dotenv_settings, init_settings, file_secret_settings

    @model_validator(mode="after")
    def require_model_credentials(self) -> "Settings":
        if self.provider == "mock":
            return self
        if not self.model or not self.model.strip():
            raise ValueError("Set MINI_AGENT_MODEL to the model name.")
        key_env = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[self.provider]
        if self.api_key is None and os.environ.get(key_env):
            self.api_key = SecretStr(os.environ[key_env])
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise ValueError(f"Set MINI_AGENT_API_KEY or {key_env}.")
        return self


def load_settings(config_path: Path | None) -> Settings:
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
        return Settings(**data)
    except ValidationError as error:
        issues = []
        for issue in error.errors(include_input=False, include_url=False):
            field = ".".join(map(str, issue["loc"])) or "configuration"
            detail = issue["msg"] if issue["type"] == "value_error" else issue["type"]
            issues.append(f"{field}: {detail}")
        raise ConfigError("\n".join(issues)) from None
    except (OSError, ValueError, SettingsError):
        raise ConfigError("Could not load settings from .env or the environment.") from None
