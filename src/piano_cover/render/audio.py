"""MIDI-to-WAV synthesis (`symusic`, `fluidsynth`, or offline `additive`) and MP3 encoding."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from piano_cover.ingest.media import resolve_ffmpeg

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SFZ_DIR = REPO_ROOT / "soundfonts" / "salamander"


def find_default_sfz() -> Path | None:
    """Return configured or locally installed Salamander Grand Piano SFZ entry file."""
    override = os.environ.get("PIANO_COVER_SFZ_PATH", "").strip()
    if override:
        cand = Path(override).expanduser()
        if cand.is_file():
            return cand
    if DEFAULT_SFZ_DIR.is_dir():
        sfzs = sorted(DEFAULT_SFZ_DIR.rglob("*.sfz"))
        if sfzs:
            preferred = [
                p for p in sfzs if "v3" in p.name.lower() or "salamander" in p.name.lower()
            ]
            return preferred[0] if preferred else sfzs[0]
    return None


def _shared_hall_reverb(
    audio: np.ndarray,
    sr: int,
    wet: float = 0.14,
    rt60: float = 1.85,
) -> np.ndarray:
    """Apply one subtle shared concert-hall convolution IR to both piano hands."""
    if wet <= 0.0 or len(audio) == 0:
        return audio
    rng = np.random.default_rng(20261216)
    ir_len = max(64, int(sr * rt60))
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.9078 * t / max(0.4, rt60))
    ir = np.zeros((ir_len, 2), dtype=np.float32)
    for delay_s, gl, gr in (
        (0.011, 0.28, 0.20),
        (0.019, 0.18, 0.26),
        (0.029, 0.20, 0.16),
        (0.043, 0.13, 0.17),
        (0.061, 0.09, 0.11),
    ):
        idx = int(delay_s * sr)
        if idx < ir_len:
            ir[idx, 0] += gl
            ir[idx, 1] += gr
    lp = butter(2, 3600.0, btype="low", fs=sr, output="sos")
    ramp = min(ir_len, int(0.022 * sr))
    for ch in range(2):
        noise = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.025
        noise[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        ir[:, ch] += sosfilt(lp, noise).astype(np.float32)
    norm = float(np.sqrt(np.mean(np.sum(ir**2, axis=0))))
    if norm > 1e-6:
        ir /= norm
    wet_sig = np.zeros_like(audio, dtype=np.float32)
    for ch in range(2):
        wet_sig[:, ch] = fftconvolve(audio[:, ch], ir[:, ch], mode="full")[: len(audio)]
    return ((1.0 - wet) * audio + wet * wet_sig).astype(np.float32)


def _measure_true_peak(audio: np.ndarray) -> float:
    os_peak = 0.0
    for ch in range(audio.shape[1]):
        up = resample_poly(audio[:, ch], 4, 1)
        os_peak = max(os_peak, float(np.max(np.abs(up))))
    return os_peak


def _render_with_pysfizz(
    midi_path: Path,
    wav_path: Path,
    sfz_path: Path | None,
    sample_rate: int = 44100,
) -> Path:
    """Render MIDI via `pysfizz` + multi-velocity SFZ (e.g. Salamander Grand Piano v3)."""
    import pysfizz

    resolved_sfz = sfz_path if (sfz_path and sfz_path.is_file()) else find_default_sfz()
    if resolved_sfz is None or not resolved_sfz.is_file():
        raise RuntimeError(
            "pysfizz backend requires a valid `.sfz` piano path (e.g. soundfonts/salamander/*.sfz)."
        )

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [n for inst in pm.instruments if not inst.is_drum for n in inst.notes]
    if not notes:
        sf.write(str(wav_path), np.zeros((sample_rate, 2), dtype=np.float32), sample_rate)
        return wav_path

    # Collect CC64 sustain intervals (supporting half-pedal depth scaling).
    pedal_ranges: list[tuple[float, float, int]] = []
    for inst in pm.instruments:
        down_t: float | None = None
        down_v = 0
        for cc in sorted(inst.control_changes, key=lambda c: c.time):
            if cc.number != 64:
                continue
            if cc.value >= 40 and down_t is None:
                down_t, down_v = float(cc.time), int(cc.value)
            elif cc.value < 40 and down_t is not None:
                pedal_ranges.append((down_t, float(cc.time), down_v))
                down_t = None
    pedal_ranges.sort(key=lambda r: r[0])

    synth = pysfizz.Synth(sample_rate=sample_rate, block_size=1024)
    synth.load_sfz_file(str(resolved_sfz))

    def _effective_on_dur(start_t: float, end_t: float) -> float:
        eff_end = end_t
        for p_st, p_en, p_val in pedal_ranges:
            if p_st <= start_t <= p_en:
                # Half-pedal (40–89) releases partway; full pedal holds to pedal lift.
                blend = 1.0 if p_val >= 90 else float((p_val - 30) / 70.0)
                eff_end = max(eff_end, end_t + blend * max(0.0, p_en - end_t))
                break
        return min(8.0, max(0.06, eff_end - start_t))

    total_end = max(n.end + 2.2 for n in notes)
    max_pedal_end = max((p[1] for p in pedal_ranges), default=0.0) + 1.8
    n_samples = int(np.ceil(max(total_end, max_pedal_end) * sample_rate))
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    for note in notes:
        pitch = max(21, min(108, int(note.pitch)))
        vel = max(1, min(127, int(note.velocity)))
        on_dur = _effective_on_dur(float(note.start), float(note.end))
        tail = 0.85 if pitch >= 72 else 1.25
        render_dur = min(9.5, on_dur + tail)
        raw = np.asarray(synth.render_note(pitch, vel, on_dur, render_dur), dtype=np.float32)
        if raw.ndim == 1:
            stereo = np.stack([raw, raw], axis=1)
        elif raw.shape[0] == 2 and raw.shape[1] != 2:
            stereo = raw.T
        else:
            stereo = raw[:, :2]

        i0 = max(0, int(round(float(note.start) * sample_rate)))
        take = min(len(stereo), n_samples - i0)
        if take > 0:
            mix[i0 : i0 + take] += stereo[:take]

    # Trim trailing silence gently with 1.2s cosine fade.
    env = np.max(np.abs(mix), axis=1)
    active = np.flatnonzero(env > 1e-4)
    if len(active) > 0:
        mix = mix[: min(len(mix), int(active[-1]) + int(1.6 * sample_rate))]

    mix = _shared_hall_reverb(mix, sample_rate, wet=0.14, rt60=1.85)
    fade_n = min(len(mix), int(1.1 * sample_rate))
    if fade_n > 1:
        mix[-fade_n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))))[
            :, None
        ]

    # Target warm concert-hall RMS ~ -17.5 dBFS with true-peak ceiling <= -1.5 dBTP.
    rms = float(np.sqrt(np.mean(mix**2)))
    if rms > 1e-6:
        target_rms = 10.0 ** (-17.5 / 20.0)
        mix *= min(4.5, target_rms / rms)

    ceiling = 10.0 ** (-1.5 / 20.0)
    knee = 0.65
    mag = np.abs(mix)
    over = mag > knee
    if np.any(over):
        mix[over] = np.sign(mix[over]) * (
            knee + (1.0 - knee) * np.tanh((mag[over] - knee) / (1.0 - knee))
        )
    tp = _measure_true_peak(mix)
    if tp > ceiling:
        mix *= ceiling / tp
    mix = np.clip(mix, -ceiling, ceiling).astype(np.float32)
    sf.write(str(wav_path), mix, sample_rate, subtype="PCM_16")
    return wav_path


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
        if sf_path is not None and sf_path.suffix.lower() == ".sfz" and sf_path.exists():
            try:
                return _render_with_pysfizz(midi_path, wav_path, sf_path, sample_rate)
            except Exception:
                pass
        try:
            return _render_with_symusic(midi_path, wav_path, sf_path, sample_rate)
        except Exception:
            if shutil.which("fluidsynth") and sf_path and sf_path.exists():
                try:
                    return _render_with_fluidsynth(midi_path, wav_path, sf_path, sample_rate)
                except Exception:
                    pass
            return _render_with_additive_piano(midi_path, wav_path, sample_rate)

    if chosen == "pysfizz":
        return _render_with_pysfizz(midi_path, wav_path, sf_path, sample_rate)
    if chosen == "symusic":
        return _render_with_symusic(midi_path, wav_path, sf_path, sample_rate)
    if chosen == "fluidsynth":
        return _render_with_fluidsynth(midi_path, wav_path, sf_path, sample_rate)
    if chosen == "additive":
        return _render_with_additive_piano(midi_path, wav_path, sample_rate)
    raise ValueError(
        f"Unknown audio backend '{backend}'. Choose: auto, pysfizz, symusic, fluidsynth, additive."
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
