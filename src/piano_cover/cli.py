"""Rich Typer CLI (`piano-cover`) for sheet music, audio/video, and live Spotify covers."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from piano_cover import __version__
from piano_cover.arrange.styles import STYLE_DESCRIPTIONS
from piano_cover.audio.pop2piano import COMPOSER_STYLES
from piano_cover.config import get_settings
from piano_cover.ingest.media import resolve_ffmpeg
from piano_cover.ingest.spotify import PipeWireRecorder, SpotifyClient
from piano_cover.models import (
    ArrangementStyle,
    AudioEngine,
    ConversionOptions,
    Difficulty,
    SongMetadata,
)
from piano_cover.pipeline import convert_song

app = typer.Typer(
    name="piano-cover",
    help="Convert songs into playable piano covers from sheet music, audio, video, or Spotify.",
    no_args_is_help=True,
)
spotify_app = typer.Typer(help="Spotify metadata & playback helpers (ToS/PKCE compliant).")
app.add_typer(spotify_app, name="spotify")
console = Console()


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@app.command()
def convert(
    source: Annotated[str, typer.Argument(help="Sheet music, audio/video path, or HTTP(S) URL.")],
    output_dir: Annotated[
        Path | None, typer.Option("-o", "--output-dir", help="Directory for output files.")
    ] = None,
    style: Annotated[
        ArrangementStyle, typer.Option("--style", case_sensitive=False)
    ] = ArrangementStyle.BALLAD,
    difficulty: Annotated[
        Difficulty, typer.Option("--difficulty", case_sensitive=False)
    ] = Difficulty.INTERMEDIATE,
    engine: Annotated[
        AudioEngine, typer.Option("--engine", case_sensitive=False)
    ] = AudioEngine.HYBRID,
    transpose: Annotated[
        int, typer.Option("--transpose", help="Semitones to transpose (-24 to +24).")
    ] = 0,
    max_span: Annotated[
        int, typer.Option("--max-span", help="Maximum hand span in semitones.")
    ] = 12,
    composer: Annotated[
        str, typer.Option("--composer", help="Pop2Piano composer preset or composer1..composer21.")
    ] = "composer1",
    soundfont: Annotated[
        Path | None, typer.Option("--soundfont", help="Optional custom .sf2/.sf3 soundfont path.")
    ] = None,
    audio_backend: Annotated[
        str, typer.Option("--audio-backend", help="auto, symusic, fluidsynth, or additive.")
    ] = "auto",
    mp3: Annotated[bool, typer.Option("--mp3", help="Also encode an MP3 copy.")] = False,
    video: Annotated[
        bool, typer.Option("--video", help="Also render a falling-notes MP4 piano roll.")
    ] = False,
    no_pdf: Annotated[bool, typer.Option("--no-pdf", help="Skip PDF sheet music export.")] = False,
    no_sheet: Annotated[
        bool, typer.Option("--no-sheet", help="Skip MusicXML/SVG/PDF sheet export.")
    ] = False,
    no_audio: Annotated[bool, typer.Option("--no-audio", help="Skip WAV rendering.")] = False,
) -> None:
    """Convert a song file or URL into MIDI, rendered piano audio, and sheet music."""
    settings = get_settings()
    out_dir = output_dir or settings.output_dir
    opts = ConversionOptions(
        engine=engine,
        style=style,
        difficulty=difficulty,
        transpose=transpose,
        max_hand_span=max_span,
        composer=composer,
        soundfont_path=soundfont or settings.resolved_soundfont_path(),
        audio_backend=audio_backend,
        device=settings.device,
        render_audio=not no_audio,
        render_mp3=mp3,
        render_sheet=not no_sheet,
        render_svg=not no_sheet,
        render_pdf=(not no_sheet and not no_pdf),
        render_video=video,
    )
    with console.status(f"Converting [bold]{source}[/bold]..."):
        result = convert_song(source, out_dir, options=opts)

    table = Table(title=f"Piano Cover Ready: {result.title}", show_header=True)
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Engine", result.engine_used)
    table.add_row(
        "Tempo / Key / Time",
        f"{result.tempo_bpm:.1f} BPM  |  {result.key_signature}  |  {result.time_signature}",
    )
    table.add_row("Notes (RH / LH)", f"{result.rh_note_count} / {result.lh_note_count}")
    table.add_row("MIDI", str(result.midi_path))
    if result.wav_path:
        table.add_row("WAV", str(result.wav_path))
    if result.mp3_path:
        table.add_row("MP3", str(result.mp3_path))
    if result.musicxml_path:
        table.add_row("MusicXML", str(result.musicxml_path))
    if result.svg_paths:
        table.add_row("SVG Pages", f"{len(result.svg_paths)} file(s)")
    if result.pdf_path:
        table.add_row("PDF", str(result.pdf_path))
    if result.video_path:
        table.add_row("Video", str(result.video_path))
    console.print(table)
    for warn in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warn}")


@app.command()
def listen(
    spotify: Annotated[
        bool,
        typer.Option("--spotify", help="Read track title/artist and auto-stop on track change."),
    ] = False,
    duration: Annotated[
        float | None,
        typer.Option("--duration", help="Max seconds to capture (Ctrl+C stops early)."),
    ] = None,
    output_dir: Annotated[Path | None, typer.Option("-o", "--output-dir")] = None,
    style: Annotated[ArrangementStyle, typer.Option("--style")] = ArrangementStyle.BALLAD,
    difficulty: Annotated[Difficulty, typer.Option("--difficulty")] = Difficulty.INTERMEDIATE,
    engine: Annotated[AudioEngine, typer.Option("--engine")] = AudioEngine.HYBRID,
    composer: Annotated[str, typer.Option("--composer")] = "composer1",
    mp3: Annotated[bool, typer.Option("--mp3")] = False,
    target: Annotated[
        str | None, typer.Option("--target", help="Explicit PipeWire target node name.")
    ] = None,
) -> None:
    """Capture live desktop playback via PipeWire (ToS-safe) and convert to a piano cover."""
    settings = get_settings()
    out_dir = output_dir or settings.output_dir
    sp_client: SpotifyClient | None = None
    track_id: str | None = None
    meta = SongMetadata(title="Live Capture", artist="PipeWire")

    if spotify:
        sp_client = SpotifyClient(settings)
        current = sp_client.get_currently_playing()
        if current is None:
            console.print(
                "[yellow]No track currently playing on Spotify. Recording untitled audio...[/yellow]"
            )
        else:
            track_id = current.track_id
            meta = SongMetadata(
                title=current.title,
                artist=current.artist,
                spotify_uri=current.uri,
                duration_sec=current.duration_ms / 1000.0 if current.duration_ms else None,
            )
            console.print(f"Listening to Spotify: [bold]{current.title}[/bold] — {current.artist}")

    recorder = PipeWireRecorder()
    with tempfile.TemporaryDirectory(prefix="piano_cover_live_") as tmp_str:
        captured_wav = Path(tmp_str) / "capture.wav"
        console.print("Recording via PipeWire (press Ctrl+C to stop)...")
        recorder.record(
            captured_wav,
            duration_sec=duration,
            target=target,
            spotify_client=sp_client,
            initial_track_id=track_id,
        )
        opts = ConversionOptions(
            engine=engine,
            style=style,
            difficulty=difficulty,
            composer=composer,
            soundfont_path=settings.resolved_soundfont_path(),
            device=settings.device,
            render_mp3=mp3,
        )
        result = convert_song(captured_wav, out_dir, options=opts, metadata_override=meta)
    console.print(f"[green]Saved piano cover for '{result.title}' to {result.output_dir}[/green]")


@spotify_app.command("status")
def spotify_status() -> None:
    """Authenticate via PKCE and display the currently playing Spotify track."""
    client = SpotifyClient()
    track = client.get_currently_playing()
    if track is None:
        console.print("Authenticated with Spotify. Nothing is currently playing.")
        return
    state = "Playing" if track.is_playing else "Paused"
    console.print(
        f"[green]{state}:[/green] [bold]{track.title}[/bold] — {track.artist} ({track.album})"
    )
    console.print(f"URI: {track.uri}")


@spotify_app.command("search")
def spotify_search(
    query: Annotated[str, typer.Argument(help="Track search query.")],
    limit: Annotated[int, typer.Option("--limit", help="Max results (capped at 10).")] = 10,
) -> None:
    """Search Spotify tracks (capped at 10 per Spotify Personal-tier API limits)."""
    tracks = SpotifyClient().search_tracks(query, limit=limit)
    table = Table(title=f"Spotify Search: {query}")
    table.add_column("Title", style="bold")
    table.add_column("Artist")
    table.add_column("Album")
    table.add_column("Duration")
    table.add_column("URI", style="dim")
    for t in tracks:
        mins, secs = divmod(t.duration_ms // 1000, 60)
        table.add_row(t.title, t.artist, t.album, f"{mins}:{secs:02d}", t.uri)
    console.print(table)


@spotify_app.command("playlists")
def spotify_playlists(limit: Annotated[int, typer.Option("--limit")] = 20) -> None:
    """List your Spotify playlists."""
    playlists = SpotifyClient().list_playlists(limit=limit)
    table = Table(title="Spotify Playlists")
    table.add_column("Name", style="bold")
    table.add_column("Tracks")
    table.add_column("ID", style="dim")
    for pl in playlists:
        table.add_row(str(pl["name"]), str(pl["tracks"]), str(pl["id"]))
    console.print(table)


@app.command()
def styles() -> None:
    """Display available arrangement styles, difficulty levels, and Pop2Piano presets."""
    table = Table(title="Arrangement Styles")
    table.add_column("Style", style="cyan")
    table.add_column("Description")
    for st, desc in STYLE_DESCRIPTIONS.items():
        table.add_row(st.value, desc)
    console.print(table)

    console.print(f"\n[bold]Difficulties:[/bold] {', '.join(d.value for d in Difficulty)}")
    console.print(
        "[bold]Pop2Piano aliases:[/bold] "
        + ", ".join(f"{k}={v}" for k, v in COMPOSER_STYLES.items())
        + "  (plus raw composer1..composer21)"
    )


@app.command()
def doctor() -> None:
    """Inspect system environment, GPU, media binaries, and optional ML/OMR backends."""
    table = Table(title=f"piano-cover v{__version__} Doctor")
    table.add_column("Component", style="cyan")
    table.add_column("Status")
    table.add_column("Notes / Install Hint")

    table.add_row(
        "Python", "[green]OK[/green]", f"{platform.python_version()} ({platform.platform()})"
    )

    # GPU / PyTorch
    if _has_module("torch"):
        import torch

        if torch.cuda.is_available():
            table.add_row(
                "CUDA GPU",
                "[green]OK[/green]",
                f"{torch.cuda.get_device_name(0)} (torch {torch.__version__})",
            )
        else:
            table.add_row("CUDA GPU", "[yellow]CPU only[/yellow]", f"torch {torch.__version__}")
    else:
        table.add_row("PyTorch \\[ml]", "[dim]optional[/dim]", 'pip install -e ".\\[ml]"')

    # Media binaries
    ffmpeg = resolve_ffmpeg()
    table.add_row(
        "ffmpeg",
        "[green]OK[/green]" if ffmpeg else "[red]MISSING[/red]",
        ffmpeg or "Install ffmpeg or imageio-ffmpeg",
    )
    fs = shutil.which("fluidsynth")
    table.add_row(
        "fluidsynth CLI",
        "[green]OK[/green]" if fs else "[dim]optional[/dim]",
        fs or "Using symusic C++ synth instead",
    )
    pw = shutil.which("pw-record")
    sink = PipeWireRecorder.detect_default_sink_monitor() if pw else None
    table.add_row(
        "PipeWire (pw-record)",
        "[green]OK[/green]" if pw else "[dim]unavailable[/dim]",
        f"{pw} (monitor: {sink or 'auto'})" if pw else "Linux desktop live capture",
    )

    # Core libraries
    for mod, label in [
        ("music21", "music21"),
        ("symusic", "symusic"),
        ("verovio", "verovio"),
        ("cairosvg", "cairosvg"),
        ("librosa", "librosa"),
        ("pretty_midi", "pretty_midi"),
    ]:
        table.add_row(
            label, "[green]OK[/green]" if _has_module(mod) else "[red]MISSING[/red]", "core"
        )

    # Optional extras
    for mod, label, hint in [
        ("spotipy", "spotipy \\[spotify]", 'pip install -e ".\\[spotify]"'),
        ("yt_dlp", "yt-dlp \\[url]", 'pip install -e ".\\[url]"'),
        ("transformers", "transformers \\[ml]", 'pip install -e ".\\[ml]"'),
        ("beat_this", "beat-this \\[ml]", 'pip install -e ".\\[ml]"'),
        ("transkun", "transkun v2 \\[ml]", 'pip install -e ".\\[ml]"'),
        ("torchfcpe", "torchfcpe \\[ml]", 'pip install -e ".\\[ml]"'),
        ("audio_separator", "audio-separator \\[stems]", 'pip install -e ".\\[stems]"'),
        ("demucs", "demucs \\[stems]", 'pip install -e ".\\[stems]"'),
        ("homr", "homr \\[omr]", 'pip install -e ".\\[omr]"'),
        ("pypdfium2", "pypdfium2 \\[omr]", 'pip install -e ".\\[omr]"'),
    ]:
        ok = _has_module(mod)
        table.add_row(
            label, "[green]OK[/green]" if ok else "[dim]optional[/dim]", "installed" if ok else hint
        )

    audiveris = shutil.which("audiveris") or shutil.which("Audiveris")
    table.add_row(
        "audiveris CLI",
        "[green]OK[/green]" if audiveris else "[dim]optional[/dim]",
        audiveris or "Optional Java OMR engine",
    )
    console.print(table)


if __name__ == "__main__":
    app()
