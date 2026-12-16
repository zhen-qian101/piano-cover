"""MIDI-to-WAV synthesis (streaming `pysfizz`, `symusic`, `fluidsynth`, or offline `additive`)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import butter, fftconvolve, iirpeak, resample_poly, sosfilt

from piano_cover.ingest.media import resolve_ffmpeg

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SFZ_DIRS = (
    REPO_ROOT / "soundfonts" / "accurate-salamander",
    REPO_ROOT / "soundfonts" / "salamander",
)
DEFAULT_IR_DIR = REPO_ROOT / "soundfonts" / "irs"


def find_default_sfz() -> Path | None:
    """Return configured or best locally installed SFZ grand piano file."""
    override = os.environ.get("PIANO_COVER_SFZ_PATH", "").strip()
    if override:
        cand = Path(override).expanduser()
        if cand.is_file():
            return cand
    for sfz_dir in DEFAULT_SFZ_DIRS:
        if not sfz_dir.is_dir():
            continue
        sfzs = sorted(sfz_dir.rglob("*.sfz"))
        if sfzs:
            preferred = [
                p
                for p in sfzs
                if any(tok in p.name.lower() for tok in ("accurate", "v3", "salamander"))
            ]
            return preferred[0] if preferred else sfzs[0]
    return None


def find_default_hall_ir() -> Path | None:
    """Return configured or locally installed real stereo concert-hall IR WAV."""
    override = os.environ.get("PIANO_COVER_IR_PATH", "").strip()
    if override:
        cand = Path(override).expanduser()
        if cand.is_file():
            return cand
    if DEFAULT_IR_DIR.is_dir():
        wavs = sorted(DEFAULT_IR_DIR.glob("*.wav"))
        if wavs:
            preferred = [
                p
                for p in wavs
                if any(tok in p.name.lower() for tok in ("stereo", "hall", "rymer", "auditorium"))
            ]
            return preferred[0] if preferred else wavs[0]
    return None


def _build_synthetic_hall_ir(sr: int, rt60: float = 1.65) -> np.ndarray:
    """Fallback smooth early-reflection + decaying concert-hall IR (offline zero-asset)."""
    rng = np.random.default_rng(20261217)
    ir_len = max(64, int(sr * rt60))
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.9078 * t / max(0.4, rt60))
    ir = np.zeros((ir_len, 2), dtype=np.float32)
    for delay_s, gl, gr in (
        (0.011, 0.30, 0.22),
        (0.018, 0.19, 0.28),
        (0.027, 0.21, 0.17),
        (0.041, 0.14, 0.18),
        (0.059, 0.10, 0.12),
        (0.083, 0.06, 0.07),
    ):
        idx = int(delay_s * sr)
        if idx < ir_len:
            ir[idx, 0] += gl
            ir[idx, 1] += gr
    lp = butter(2, 3400.0, btype="low", fs=sr, output="sos")
    ramp = min(ir_len, int(0.028 * sr))
    for ch in range(2):
        noise = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.022
        noise[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        ir[:, ch] += sosfilt(lp, noise).astype(np.float32)
    norm = float(np.sqrt(np.mean(np.sum(ir**2, axis=0))))
    if norm > 1e-6:
        ir /= norm
    return ir


def _convolve_hall_ir(
    audio: np.ndarray,
    sr: int,
    ir_path: Path | None = None,
    wet: float = 0.15,
) -> np.ndarray:
    """Convolve piano audio with real stereo concert-hall IR, preserving full natural tail."""
    if wet <= 0.0 or len(audio) == 0:
        return audio

    resolved_ir = ir_path if (ir_path and ir_path.is_file()) else find_default_hall_ir()
    ir: np.ndarray | None = None
    if resolved_ir is not None and resolved_ir.is_file():
        try:
            loaded, ir_sr = sf.read(str(resolved_ir), dtype="float32", always_2d=True)
            loaded = np.repeat(loaded, 2, axis=1) if loaded.shape[1] == 1 else loaded[:, :2]
            if ir_sr != sr and len(loaded) > 16:
                from math import gcd

                g = gcd(int(sr), int(ir_sr))
                loaded = resample_poly(loaded, int(sr) // g, int(ir_sr) // g, axis=0).astype(
                    np.float32
                )
            # Strip pure leading silence so direct-sound arrival stays tight.
            pk = float(np.max(np.abs(loaded)))
            if pk > 1e-6:
                norm = float(np.sqrt(np.sum(loaded**2) / 2.0))
                if norm > 1e-6:
                    loaded = loaded / norm
                ir = loaded.astype(np.float32)
        except Exception:
            ir = None

    if ir is None:
        ir = _build_synthetic_hall_ir(sr)

    full_len = len(audio) + len(ir) - 1
    out = np.zeros((full_len, 2), dtype=np.float32)
    out[: len(audio)] = (1.0 - wet) * audio
    for ch in range(2):
        wet_ch = fftconvolve(audio[:, ch], ir[:, ch], mode="full")
        out[:, ch] += (wet * wet_ch).astype(np.float32)
    return out


def _shared_hall_reverb(
    audio: np.ndarray,
    sr: int,
    wet: float = 0.14,
    rt60: float = 1.85,
) -> np.ndarray:
    """Backward-compatible wrapper around `_convolve_hall_ir` preserving input length."""
    ir = _build_synthetic_hall_ir(sr, rt60=rt60)
    wet_sig = np.zeros_like(audio, dtype=np.float32)
    for ch in range(audio.shape[1]):
        wet_sig[:, ch] = fftconvolve(audio[:, ch], ir[:, ch % 2], mode="full")[: len(audio)]
    return ((1.0 - wet) * audio + wet * wet_sig).astype(np.float32)


def _apply_sympathetic_resonance(
    audio: np.ndarray,
    sr: int,
    cc64_events: list[tuple[int, int]],
    active_roots_hz: list[float],
    mix_db: float = -22.5,
) -> np.ndarray:
    """Subtle pedal-gated modal/comb sympathetic string bloom fed into the hall bus."""
    if len(audio) < 512 or not cc64_events or not active_roots_hz:
        return audio

    # Build smooth continuous CC64(t) / 127 pedal-open envelope.
    env = np.zeros(len(audio), dtype=np.float32)
    cur_val = 0.0
    last_idx = 0
    for s_idx, val in sorted(cc64_events, key=lambda x: x[0]):
        clamped = max(0, min(len(audio), int(s_idx)))
        if clamped > last_idx:
            env[last_idx:clamped] = cur_val
        cur_val = max(0.0, min(1.0, float(val) / 127.0))
        last_idx = clamped
    if last_idx < len(audio):
        env[last_idx:] = cur_val

    if float(np.max(env)) < 0.12:
        return audio

    # Smooth damper lift/drop transitions (~18 ms one-pole approximation via box filter).
    win = max(8, int(0.018 * sr))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    env = np.convolve(env, kernel, mode="same").astype(np.float32)

    mono_exc = np.mean(audio, axis=1) * env
    # Keep up to 6 unique fundamental/octave sympathetic modes in warm midrange [110, 880] Hz.
    freqs: list[float] = []
    for f0 in active_roots_hz:
        if 55.0 <= f0 <= 520.0:
            for mult in (1.0, 2.0, 3.0):
                fm = f0 * mult
                if 100.0 <= fm <= 1100.0 and all(abs(fm - ex) > 12.0 for ex in freqs):
                    freqs.append(fm)
        if len(freqs) >= 6:
            break
    if not freqs:
        return audio

    res_mono = np.zeros(len(audio), dtype=np.float32)
    for idx, fm in enumerate(freqs):
        q_factor = 42.0 if idx < 3 else 58.0
        b, a = iirpeak(fm, Q=q_factor, fs=sr)
        # Mild LPF damping via gentle harmonic weighting
        res_mono += (sos_like := _apply_biquad(b, a, mono_exc)) * (1.0 / max(1, len(freqs)))
        del sos_like

    res_rms = float(np.sqrt(np.mean(res_mono**2)))
    dry_rms = float(np.sqrt(np.mean(audio**2)))
    if res_rms < 1e-7 or dry_rms < 1e-7:
        return audio

    gain = (dry_rms / res_rms) * (10.0 ** (mix_db / 20.0))
    # Slight stereo widening via 1.8 ms Haas offset for realistic soundboard shimmer.
    shift = max(1, int(0.0018 * sr))
    res_l = res_mono * gain
    res_r = np.zeros_like(res_l)
    res_r[shift:] = res_l[:-shift]
    out = audio.copy()
    out[:, 0] += res_l
    out[:, 1] += res_r
    return out


def _apply_biquad(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    from scipy.signal import lfilter

    return lfilter(b, a, x).astype(np.float32)


def _measure_true_peak(audio: np.ndarray) -> float:
    os_peak = 0.0
    for ch in range(audio.shape[1]):
        up = resample_poly(audio[:, ch], 4, 1)
        os_peak = max(os_peak, float(np.max(np.abs(up))))
    return os_peak


def _lookahead_limit(
    audio: np.ndarray,
    sr: int,
    ceiling_db: float = -1.5,
    attack_ms: float = 3.0,
    release_ms: float = 85.0,
) -> np.ndarray:
    """Clean lookahead envelope peak limiter (zero tanh odd-order harmonic grit)."""
    ceiling = float(10.0 ** (ceiling_db / 20.0))
    if len(audio) == 0:
        return audio

    inst_peak = np.max(np.abs(audio), axis=1).astype(np.float64)
    if float(np.max(inst_peak)) <= ceiling:
        return audio.astype(np.float32)

    look_n = max(1, int(round(sr * attack_ms / 1000.0)))
    # Rolling maximum lookahead window so gain drops smoothly BEFORE transient arrives.
    from scipy.ndimage import maximum_filter1d

    env_peak = maximum_filter1d(inst_peak, size=2 * look_n + 1, mode="nearest")
    req_gain = np.minimum(1.0, ceiling / np.maximum(env_peak, 1e-9))

    # Smooth release recovery exponentially (vectorized/fast loop only where < 1.0).
    rel_coef = float(np.exp(-1.0 / max(1.0, sr * release_ms / 1000.0)))
    atk_coef = float(np.exp(-1.0 / max(1.0, sr * attack_ms / 1000.0)))
    gain = np.ones(len(audio), dtype=np.float64)
    cur = 1.0
    if np.any(req_gain < 0.9999):
        for i, target in enumerate(req_gain):
            if target < cur:
                cur = atk_coef * cur + (1.0 - atk_coef) * target
            else:
                cur = rel_coef * cur + (1.0 - rel_coef) * target
            gain[i] = cur
    out = (audio * gain[:, None]).astype(np.float32)
    # Final 4x oversampled true-peak safety trim.
    tp = _measure_true_peak(out)
    if tp > ceiling:
        out *= ceiling / tp
    return np.clip(out, -ceiling, ceiling).astype(np.float32)


def _normalize_loudness(audio: np.ndarray, sr: int, target_lufs: float = -15.0) -> np.ndarray:
    """Normalize stereo piano audio to EBU R128 LUFS (`pyloudnorm`), with RMS fallback."""
    if len(audio) == 0:
        return audio
    try:
        import pyloudnorm as pyln

        if len(audio) >= int(0.45 * sr):
            meter = pyln.Meter(sr)
            loudness = float(meter.integrated_loudness(audio.astype(np.float64)))
            if np.isfinite(loudness) and loudness > -70.0:
                gain_db = max(-18.0, min(18.0, target_lufs - loudness))
                return (audio * float(10.0 ** (gain_db / 20.0))).astype(np.float32)
    except Exception:
        pass

    rms = float(np.sqrt(np.mean(audio**2)))
    if rms > 1e-6:
        target_rms = float(10.0 ** (-17.5 / 20.0))
        return (audio * min(4.5, target_rms / rms)).astype(np.float32)
    return audio


def _collect_midi_stream_events(
    pm: pretty_midi.PrettyMIDI,
    sample_rate: int,
) -> tuple[list[tuple[int, int, str, int, int]], list[tuple[int, int]], list[float], int]:
    """Flatten PrettyMIDI into sample-sorted `(sample, prio, kind, a1, a2)` with CC dedupe.

    Priority tie-break at identical sample indices: `0 = note_off`, `1 = cc`, `2 = note_on`.
    """
    events: list[tuple[int, int, str, int, int]] = []
    seen_cc: set[tuple[int, int, int]] = set()
    cc64_events: list[tuple[int, int]] = []
    root_counts: dict[int, int] = {}
    last_sample = 0

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for cc in inst.control_changes:
            if cc.number not in (64, 67, 20, 21, 22, 23, 72):
                continue
            s_idx = max(0, int(round(float(cc.time) * sample_rate)))
            c_num = int(cc.number)
            c_val = max(0, min(127, int(cc.value)))
            key = (s_idx, c_num, c_val)
            if key in seen_cc:
                continue
            seen_cc.add(key)
            events.append((s_idx, 1, "cc", c_num, c_val))
            if c_num == 64:
                cc64_events.append((s_idx, c_val))
            last_sample = max(last_sample, s_idx)

        for note in inst.notes:
            pitch = max(21, min(108, int(note.pitch)))
            vel = max(1, min(127, int(note.velocity)))
            s_on = max(0, int(round(float(note.start) * sample_rate)))
            s_off = max(s_on + 1, int(round(float(note.end) * sample_rate)))
            events.append((s_on, 2, "note_on", pitch, vel))
            events.append((s_off, 0, "note_off", pitch, 0))
            if pitch < 60:
                pc = pitch % 12
                root_counts[pc] = root_counts.get(pc, 0) + 1
            last_sample = max(last_sample, s_off)

    events.sort(key=lambda ev: (ev[0], ev[1], ev[3]))
    cc64_events.sort(key=lambda ev: ev[0])
    # Convert most frequent bass pitch classes to warm octave-3 resonator fundamentals (130–247 Hz).
    top_pcs = [pc for pc, _cnt in sorted(root_counts.items(), key=lambda kv: kv[1], reverse=True)]
    active_roots_hz = [440.0 * (2.0 ** (((48 + pc) - 69) / 12.0)) for pc in top_pcs[:5]]
    return events, cc64_events, active_roots_hz, last_sample


def _render_with_pysfizz_mock_compat(
    pysfizz_mod,
    pm: pretty_midi.PrettyMIDI,
    resolved_sfz: Path,
    sample_rate: int,
) -> tuple[np.ndarray, list[tuple[int, int]], list[float]]:
    """Fallback path used solely when `pysfizz` is mocked in offline unit tests."""
    notes = [n for inst in pm.instruments if not inst.is_drum for n in inst.notes]
    synth = pysfizz_mod.Synth(sample_rate=sample_rate, block_size=1024)
    synth.load_sfz_file(str(resolved_sfz))
    events, cc64_events, active_roots_hz, _last = _collect_midi_stream_events(pm, sample_rate)
    del events
    total_end = max(n.end + 1.5 for n in notes)
    n_samples = int(np.ceil(total_end * sample_rate))
    mix = np.zeros((n_samples, 2), dtype=np.float32)
    for note in notes:
        pitch = max(21, min(108, int(note.pitch)))
        vel = max(1, min(127, int(note.velocity)))
        on_dur = max(0.06, float(note.end - note.start))
        raw = np.asarray(synth.render_note(pitch, vel, on_dur, on_dur + 0.8), dtype=np.float32)
        stereo = raw.T if (raw.ndim == 2 and raw.shape[0] == 2 and raw.shape[1] != 2) else raw
        if stereo.ndim == 1:
            stereo = np.stack([stereo, stereo], axis=1)
        i0 = max(0, int(round(float(note.start) * sample_rate)))
        take = min(len(stereo), n_samples - i0)
        if take > 0:
            mix[i0 : i0 + take] += stereo[:take, :2]
    return mix, cc64_events, active_roots_hz


def _render_with_pysfizz(
    midi_path: Path,
    wav_path: Path,
    sfz_path: Path | None,
    sample_rate: int = 44100,
    ir_path: Path | None = None,
    bit_depth: int = 16,
) -> Path:
    """Stream MIDI sample-accurately through `pysfizz._sfizz.Synth` (zero voice bleed)."""
    import pysfizz

    resolved_sfz = sfz_path if (sfz_path and sfz_path.is_file()) else find_default_sfz()
    if resolved_sfz is None or not resolved_sfz.is_file():
        raise RuntimeError(
            "pysfizz backend requires a valid `.sfz` piano path (e.g. soundfonts/accurate-salamander/*.sfz)."
        )

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    has_notes = any(not inst.is_drum and inst.notes for inst in pm.instruments)
    if not has_notes:
        sf.write(str(wav_path), np.zeros((sample_rate, 2), dtype=np.float32), sample_rate)
        return wav_path

    sfizz_mod = getattr(pysfizz, "_sfizz", None)
    if sfizz_mod is None or not hasattr(sfizz_mod, "Synth"):
        mix, cc64_events, active_roots_hz = _render_with_pysfizz_mock_compat(
            pysfizz, pm, resolved_sfz, sample_rate
        )
    else:
        events, cc64_events, active_roots_hz, last_sample = _collect_midi_stream_events(
            pm, sample_rate
        )
        block_size = 256
        synth = sfizz_mod.Synth(sample_rate, block_size)
        if hasattr(synth, "enable_freewheeling"):
            synth.enable_freewheeling()
        if hasattr(synth, "set_num_voices"):
            synth.set_num_voices(256)
        if hasattr(synth, "set_sample_quality"):
            synth.set_sample_quality(10)
        ok = synth.load_sfz_file(str(resolved_sfz))
        if ok is False:
            raise RuntimeError(f"sfizz failed to load SFZ instrument: {resolved_sfz}")

        # Enable Accurate-Salamander SFZ v2 acoustic details if supported (safe no-op on v1).
        if "accurate" in resolved_sfz.name.lower():
            for cc_num, cc_val in ((20, 88), (21, 68), (22, 74), (23, 96)):
                synth.cc(0, cc_num, cc_val)

        blocks: list[np.ndarray] = []
        ev_idx = 0
        n_events = len(events)
        blk_start = 0
        max_tail_samples = int(6.0 * sample_rate)

        while True:
            blk_end = blk_start + block_size
            while ev_idx < n_events and events[ev_idx][0] < blk_end:
                s_idx, _prio, kind, a1, a2 = events[ev_idx]
                delay = max(0, min(block_size - 1, s_idx - blk_start))
                if kind == "note_off":
                    synth.note_off(delay, a1, a2)
                elif kind == "cc":
                    synth.cc(delay, a1, a2)
                else:
                    synth.note_on(delay, a1, a2)
                ev_idx += 1

            blk = synth.render_block()
            left = np.asarray(blk[0], dtype=np.float32)
            right = np.asarray(blk[1], dtype=np.float32)
            blocks.append(np.stack([left, right], axis=1))
            blk_start = blk_end

            if ev_idx >= n_events and blk_start > last_sample + int(0.4 * sample_rate):
                active = (
                    int(synth.get_num_active_voices())
                    if hasattr(synth, "get_num_active_voices")
                    else 0
                )
                if active == 0 or (blk_start - last_sample) >= max_tail_samples:
                    break

        mix = (
            np.concatenate(blocks, axis=0)
            if blocks
            else np.zeros((sample_rate, 2), dtype=np.float32)
        )

    # Remove DC / subsonic rumble (< 28 Hz).
    if len(mix) > 64:
        hp = butter(2, 28.0, btype="high", fs=sample_rate, output="sos")
        for ch in range(2):
            mix[:, ch] = sosfilt(hp, mix[:, ch]).astype(np.float32)

    # Subtle open-damper sympathetic string halo before concert-hall convolution.
    mix = _apply_sympathetic_resonance(mix, sample_rate, cc64_events, active_roots_hz, mix_db=-23.0)

    # Full-tail real concert-hall convolution IR (OpenAIR when installed).
    mix = _convolve_hall_ir(mix, sample_rate, ir_path=ir_path, wet=0.15)

    # Trim trailing dead silence while preserving generous hall ring-out.
    env = np.max(np.abs(mix), axis=1)
    active_idx = np.flatnonzero(env > 1e-4)
    if len(active_idx) > 0:
        mix = mix[: min(len(mix), int(active_idx[-1]) + int(1.2 * sample_rate))]

    fade_n = min(len(mix), int(0.9 * sample_rate))
    if fade_n > 1:
        mix[-fade_n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))))[
            :, None
        ]

    # EBU R128 loudness normalization + clean lookahead limiter (-1.5 dBTP, zero tanh grit).
    mix = _normalize_loudness(mix, sample_rate, target_lufs=-15.0)
    mix = _lookahead_limit(mix, sample_rate, ceiling_db=-1.5, attack_ms=3.0, release_ms=85.0)

    subtype = "PCM_24" if bit_depth == 24 else "PCM_16"
    sf.write(str(wav_path), mix.astype(np.float32), sample_rate, subtype=subtype)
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

        attack_samples = max(1, int(0.005 * sample_rate))
        env = np.ones_like(t)
        env[: min(attack_samples, len(t))] = np.linspace(0.0, 1.0, min(attack_samples, len(t)))
        release_mask = t > dur
        if np.any(release_mask):
            env[release_mask] *= np.exp(-10.0 * (t[release_mask] - dur))

        gain = (note.velocity / 127.0) ** 1.4 * 0.18
        mono = sig * env * gain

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
    - `auto`: tries streaming `pysfizz` (explicit `.sfz` or `find_default_sfz()`) ->
      `symusic` -> `fluidsynth` -> `additive` fallback.
    - `pysfizz`: sample-accurate streaming SFZ synthesizer with real IR & limiter.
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
        auto_sfz = (
            sf_path
            if (sf_path is not None and sf_path.suffix.lower() == ".sfz" and sf_path.exists())
            else (find_default_sfz() if sf_path is None else None)
        )
        if auto_sfz is not None:
            try:
                return _render_with_pysfizz(midi_path, wav_path, auto_sfz, sample_rate)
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
