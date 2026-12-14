"""ToS- and DRM-compliant Spotify PKCE metadata client and PipeWire loopback recorder.

Spotify Web API notes (2025-2026 Personal tier):
- App owner requires Spotify Premium; max 5 allowlisted dev users; search capped at 10 results.
- Deprecated endpoints (`audio-features`, `audio-analysis`, `recommendations`, `preview_url`)
  are intentionally NOT called.
- Audio capture uses PipeWire desktop loopback (`pw-record`) on the user's own output sink monitor
  so DRM is never bypassed or decrypted.
"""

from __future__ import annotations

import json
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from piano_cover.config import Settings, get_settings

SPOTIFY_SCOPES = "user-read-currently-playing user-read-playback-state playlist-read-private"


@dataclass
class SpotifyTrackInfo:
    """Lightweight Spotify track metadata returned from allowed Web API endpoints."""

    track_id: str
    uri: str
    title: str
    artist: str
    album: str
    duration_ms: int
    is_playing: bool = False
    progress_ms: int = 0


class SpotifyClient:
    """Lazy-initialized Spotify Web API client using OAuth 2.0 PKCE (no client secret)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._sp = None

    def _client(self):
        if self._sp is not None:
            return self._sp
        if not self.settings.spotify_client_id:
            raise RuntimeError(
                "SPOTIFY_CLIENT_ID is not configured. See docs/SPOTIFY_SETUP.md to set up .env."
            )
        try:
            import spotipy
            from spotipy.oauth2 import SpotifyPKCE
        except ImportError as exc:
            raise RuntimeError(
                'Spotify integration requires spotipy. Install with: pip install -e ".[spotify]"'
            ) from exc

        auth = SpotifyPKCE(
            client_id=self.settings.spotify_client_id,
            redirect_uri=self.settings.spotify_redirect_uri,
            scope=SPOTIFY_SCOPES,
            cache_path=str(self.settings.spotify_cache_path),
            open_browser=True,
        )
        self._sp = spotipy.Spotify(auth_manager=auth)
        return self._sp

    @staticmethod
    def _parse_track(
        item: dict, is_playing: bool = False, progress_ms: int = 0
    ) -> SpotifyTrackInfo:
        artists = ", ".join(a.get("name", "") for a in item.get("artists", []) if a.get("name"))
        album = (item.get("album") or {}).get("name", "")
        return SpotifyTrackInfo(
            track_id=str(item.get("id", "")),
            uri=str(item.get("uri", "")),
            title=str(item.get("name", "Unknown Track")),
            artist=artists or "Unknown Artist",
            album=str(album),
            duration_ms=int(item.get("duration_ms", 0) or 0),
            is_playing=is_playing,
            progress_ms=progress_ms,
        )

    def get_currently_playing(self) -> SpotifyTrackInfo | None:
        """Return currently playing track metadata, or None if idle/paused."""
        sp = self._client()
        data = sp.currently_playing()
        if not data or not data.get("item"):
            return None
        return self._parse_track(
            data["item"],
            is_playing=bool(data.get("is_playing", False)),
            progress_ms=int(data.get("progress_ms", 0) or 0),
        )

    def search_tracks(self, query: str, limit: int = 10) -> list[SpotifyTrackInfo]:
        """Search tracks (clamped to <= 10 results per Spotify Feb 2026 Personal-tier cap)."""
        clamped_limit = max(1, min(10, int(limit)))
        sp = self._client()
        res = sp.search(q=query, type="track", limit=clamped_limit)
        items = (res.get("tracks") or {}).get("items") or []
        return [self._parse_track(item) for item in items]

    def list_playlists(self, limit: int = 20) -> list[dict[str, str | int]]:
        """List current user's playlists."""
        sp = self._client()
        res = sp.current_user_playlists(limit=max(1, min(50, int(limit))))
        out: list[dict[str, str | int]] = []
        for item in res.get("items") or []:
            tracks_info = item.get("tracks") or item.get("items") or {}
            out.append(
                {
                    "id": str(item.get("id", "")),
                    "name": str(item.get("name", "")),
                    "tracks": int(tracks_info.get("total", 0) or 0),
                }
            )
        return out

    def get_playlist_tracks(self, playlist_id: str, limit: int = 50) -> list[SpotifyTrackInfo]:
        """Fetch tracks from a playlist."""
        sp = self._client()
        res = sp.playlist_items(playlist_id, limit=max(1, min(100, int(limit))))
        out: list[SpotifyTrackInfo] = []
        for entry in res.get("items") or []:
            track = entry.get("track") or entry.get("item")
            if track and track.get("type") == "track":
                out.append(self._parse_track(track))
        return out


class PipeWireRecorder:
    """Record live desktop output audio via PipeWire (`pw-record`)."""

    @staticmethod
    def is_available() -> bool:
        return shutil.which("pw-record") is not None

    @staticmethod
    def detect_default_sink_monitor() -> str | None:
        """Discover the default PipeWire audio sink monitor node name."""
        # Prefer `pactl` when present because `.monitor` naming is explicit.
        if shutil.which("pactl"):
            proc = subprocess.run(
                ["pactl", "get-default-sink"], capture_output=True, text=True, timeout=5
            )
            sink = proc.stdout.strip()
            if proc.returncode == 0 and sink:
                return f"{sink}.monitor"

        # Fallback: parse `pw-dump` for default sink metadata / Audio/Sink node.
        if shutil.which("pw-dump"):
            try:
                proc = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=5)
                if proc.returncode == 0:
                    objects = json.loads(proc.stdout)
                    default_name: str | None = None
                    for obj in objects:
                        if obj.get("type") == "PipeWire:Interface:Metadata":
                            for meta in obj.get("metadata") or []:
                                if meta.get("key") == "default.audio.sink":
                                    val = meta.get("value")
                                    if isinstance(val, dict):
                                        default_name = val.get("name")
                                    break
                    if default_name:
                        return default_name
            except Exception:
                pass
        return None

    def record(
        self,
        output_wav: Path,
        duration_sec: float | None = None,
        sample_rate: int = 44100,
        target: str | None = None,
        spotify_client: SpotifyClient | None = None,
        initial_track_id: str | None = None,
    ) -> Path:
        """Record playback audio from PipeWire sink monitor to a stereo WAV file.

        Stops cleanly on `duration_sec`, SIGINT (Ctrl+C), or Spotify track change
        when `spotify_client` and `initial_track_id` are supplied.
        """
        pw_record = shutil.which("pw-record")
        if not pw_record:
            raise RuntimeError(
                "PipeWire `pw-record` binary not found. Install pipewire-bin or pass a local audio file."
            )

        output_wav = Path(output_wav)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        chosen_target = target or self.detect_default_sink_monitor()

        cmd = [
            pw_record,
            "--rate",
            str(sample_rate),
            "--channels",
            "2",
            "--format",
            "s16",
        ]
        if chosen_target:
            cmd.extend(["--target", chosen_target])
        cmd.append(str(output_wav))

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        start_time = time.monotonic()
        try:
            while proc.poll() is None:
                time.sleep(0.5)
                if duration_sec is not None and (time.monotonic() - start_time) >= duration_sec:
                    break
                if spotify_client is not None and initial_track_id:
                    try:
                        current = spotify_client.get_currently_playing()
                        if current is not None and current.track_id != initial_track_id:
                            break
                        if current is None and (time.monotonic() - start_time) > 5.0:
                            break
                    except Exception:
                        pass
        except KeyboardInterrupt:
            pass
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

        if not output_wav.exists() or output_wav.stat().st_size == 0:
            stderr = (proc.stderr.read().decode(errors="ignore") if proc.stderr else "").strip()
            raise RuntimeError(f"PipeWire recording produced no audio. {stderr}")
        return output_wav
