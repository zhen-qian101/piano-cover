"""Input ingestion utilities for sheet music, audio/video files, URLs, and Spotify."""

from piano_cover.ingest.media import (
    detect_input_type,
    download_url_audio,
    extract_audio,
    resolve_ffmpeg,
)
from piano_cover.ingest.score import ParsedScore, classify_score, load_symbolic_score

__all__ = [
    "ParsedScore",
    "classify_score",
    "detect_input_type",
    "download_url_audio",
    "extract_audio",
    "load_symbolic_score",
    "resolve_ffmpeg",
]
