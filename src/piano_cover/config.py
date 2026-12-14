"""Runtime configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for piano-cover."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    output_dir: Path = Field(default=Path("outputs"), alias="PIANO_COVER_OUTPUT_DIR")
    soundfont_path: Path | None = Field(default=None, alias="PIANO_COVER_SOUNDFONT_PATH")
    device: str = Field(default="auto", alias="PIANO_COVER_DEVICE")
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")

    spotify_client_id: str | None = Field(default=None, alias="SPOTIFY_CLIENT_ID")
    spotify_redirect_uri: str = Field(
        default="http://127.0.0.1:8888/callback",
        alias="SPOTIFY_REDIRECT_URI",
    )
    spotify_cache_path: Path = Field(default=Path(".spotify_cache"), alias="SPOTIFY_CACHE_PATH")

    def resolved_device(self) -> str:
        """Resolve `auto` to `cuda` when PyTorch CUDA is available, else `cpu`."""
        if self.device and self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        return "cpu"

    def resolved_soundfont_path(self) -> Path | None:
        """Return configured soundfont path only if it is non-empty and exists."""
        if self.soundfont_path is None:
            return None
        sf_str = str(self.soundfont_path).strip()
        if not sf_str:
            return None
        path = Path(sf_str)
        return path if path.exists() else None


def get_settings() -> Settings:
    """Instantiate Settings from current environment and `.env`."""
    return Settings()
