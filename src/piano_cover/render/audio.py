"""MIDI-to-WAV synthesis (`symusic`, `fluidsynth`, or offline `additive`) and MP3 encoding."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from piano_cover.ingest.media import resolve_ffmpeg


def _render_with_symusic(
    midi_path: Path,
    wav_path: Path,
    soundfont_path: Path | None,
    sample_rate: int,
) -> Path:
    """Render MIDI to stereo WAV using symusic's C++ prestosynth engine."""
    from symusic import BuiltInSF3, Score, Synthesizer, dump_wav

    score = Score(str(midi_path))
    if soundfont_path is not None and soundfont_path.exists():
        synth = Synthesizer(sf_path=str(soundfont_path), sample_rate=sample_rate)
    else:
        sf_path = BuiltInSF3.MuseScoreGeneral().path(download=True)
        synth = Synthesizer(sf_path=str(sf_path), sample_rate=sample_rate)
    audio = synth.render(score, stereo=True)
    dump_wav(str(wav_path), audio, sample_rate=sample_rate, use_int16=True)
    return wav_path


def _render_with_fluidsynth(
    midi_path: Path,
    wav_path: Path,
    soundfont_path: Path | None,
    sample_rate: int,
) -> Path:
    """Render MIDI to WAV using system `fluidsynth` CLI."""
    fs_bin = shutil.which("fluidsynth")
    if not fs_bin:
        raise RuntimeError("fluidsynth CLI is not installed.")
    if soundfont_path is None or not soundfont_path.exists():
        raise RuntimeError("fluidsynth backend requires a valid `.sf2`/`.sf3` soundfont path.")

    cmd = [
        fs_bin,
        "-ni",
        str(soundfont_path),
        str(midi_path),
        "-F",
        str(wav_path),
        "-r",
        str(sample_rate),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"fluidsynth failed ({proc.returncode}): {proc.stderr.strip()[-500:]}")
    return wav_path


def _render_with_additive_piano(
    midi_path: Path,
    wav_path: Path,
    sample_rate: int = 44100,
) -> Path:
    """Pure-NumPy damped harmonic additive piano synthesizer (offline zero-dependency fallback)."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [n for inst in pm.instruments for n in inst.notes]
    if not notes:
        silence = np.zeros((sample_rate, 2), dtype=np.float32)
        sf.write(str(wav_path), silence, sample_rate)
        return wav_path

    # Collect sustain pedal intervals for gentle release lengthening.
    pedal_ranges: list[tuple[float, float]] = []
    for inst in pm.instruments:
        down_t: float | None = None
        for cc in sorted(inst.control_changes, key=lambda c: c.time):
            if cc.number != 64:
                continue
            if cc.value >= 64 and down_t is None:
                down_t = float(cc.time)
            elif cc.value < 64 and down_t is not None:
                pedal_ranges.append((down_t, float(cc.time)))
                down_t = None

    total_end = max(n.end for n in notes) + 1.2
    n_samples = int(np.ceil(total_end * sample_rate))
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    harmonics = ((1.0, 1.00, 2.2), (2.0, 0.42, 3.3), (3.0, 0.18, 4.5), (4.0, 0.08, 6.0))
    for note in notes:
        freq = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
        start_t = float(note.start)
        end_t = float(note.end)
        for p_start, p_end in pedal_ranges:
            if p_start <= start_t <= p_end:
                end_t = max(end_t, p_end)
                break
        release_sec = 0.25
        dur = max(0.08, end_t - start_t)
        total_note_sec = dur + release_sec

        i0 = int(start_t * sample_rate)
        length = int(total_note_sec * sample_rate)
        i1 = min(n_samples, i0 + length)
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0, dtype=np.float32) / float(sample_rate)

        sig = np.zeros_like(t)
        for mult, amp, decay in harmonics:
            h_freq = freq * mult
            if h_freq >= sample_rate * 0.48:
                continue
            sig += amp * np.sin(2.0 * np.pi * h_freq * t) * np.exp(-decay * t)

        # Crisp piano hammer attack + smooth tail release.
        attack_samples = max(1, int(0.005 * sample_rate))
        env = np.ones_like(t)
        env[: min(attack_samples, len(t))] = np.linspace(0.0, 1.0, min(attack_samples, len(t)))
        release_mask = t > dur
        if np.any(release_mask):
            env[release_mask] *= np.exp(-10.0 * (t[release_mask] - dur))

        gain = (note.velocity / 127.0) ** 1.4 * 0.18
        mono = sig * env * gain

        # Stereo pan mirroring keyboard position (bass slightly left, treble slightly right).
        pan = float(np.clip((note.pitch - 21) / 87.0, 0.0, 1.0))
        left_gain = float(np.cos(pan * np.pi / 2.0))
        right_gain = float(np.sin(pan * np.pi / 2.0))
        mix[i0:i1, 0] += mono * left_gain
        mix[i0:i1, 1] += mono * right_gain

    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix *= 0.95 / peak
    sf.write(str(wav_path), mix, sample_rate)
    return wav_path


def render_midi_to_wav(
    midi_path: Path,
    wav_path: Path,
    soundfont_path: Path | None = None,
    sample_rate: int = 44100,
    backend: str = "auto",
) -> Path:
    """Render a MIDI file to stereo WAV audio.

    Backends:
    - `auto`: tries `symusic` -> `fluidsynth` (if soundfont given) -> `additive` fallback.
    - `symusic`: C++ prestosynth SoundFont synthesizer.
    - `fluidsynth`: system `fluidsynth` CLI.
    - `additive`: pure-NumPy damped harmonic piano synthesizer (offline zero-dep).
    """
    midi_path = Path(midi_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf_path = Path(soundfont_path) if soundfont_path else None

    chosen = backend.lower()
    if chosen == "auto":
        try:
            return _render_with_symusic(midi_path, wav_path, sf_path, sample_rate)
        except Exception:
            if shutil.which("fluidsynth") and sf_path and sf_path.exists():
                try:
                    return _render_with_fluidsynth(midi_path, wav_path, sf_path, sample_rate)
                except Exception:
                    pass
            return _render_with_additive_piano(midi_path, wav_path, sample_rate)

    if chosen == "symusic":
        return _render_with_symusic(midi_path, wav_path, sf_path, sample_rate)
    if chosen == "fluidsynth":
        return _render_with_fluidsynth(midi_path, wav_path, sf_path, sample_rate)
    if chosen == "additive":
        return _render_with_additive_piano(midi_path, wav_path, sample_rate)
    raise ValueError(
        f"Unknown audio backend '{backend}'. Choose: auto, symusic, fluidsynth, additive."
    )


def encode_audio(wav_path: Path, output_path: Path, bitrate: str = "192k") -> Path:
    """Transcode WAV audio to MP3/FLAC/M4A via ffmpeg (or imageio-ffmpeg)."""
    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("Encoding audio requires ffmpeg (or imageio-ffmpeg).")
    wav_path = Path(wav_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [ffmpeg_bin, "-y", "-i", str(wav_path)]
    if output_path.suffix.lower() == ".mp3":
        cmd.extend(["-codec:a", "libmp3lame", "-b:a", bitrate])
    cmd.append(str(output_path))

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Audio encoding failed ({proc.returncode}): {proc.stderr.strip()[-500:]}"
        )
    return output_path
