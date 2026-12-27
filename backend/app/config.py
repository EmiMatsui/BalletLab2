"""Local application settings, read from the environment or the repository's .env file."""

from pathlib import Path
from typing import Final

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT: Final = Path(__file__).resolve().parents[2]

# Not a setting: exposing the API beyond this machine needs a security design first.
BIND_HOST: Final = "127.0.0.1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BALLETLAB_", env_file=REPO_ROOT / ".env", extra="ignore"
    )

    backend_port: int = Field(default=8010, ge=1024, le=65535)
