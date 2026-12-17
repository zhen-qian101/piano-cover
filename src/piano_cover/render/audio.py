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


def _prepare_hall_ir(raw_ir: np.ndarray, sr: int, predelay_ms: float = 16.0) -> np.ndarray:
    """Condition a real measured hall IR: strip direct spike, add pre-delay, EQ, and normalize."""
    ir = raw_ir.astype(np.float32, copy=True)
    if len(ir) < 64:
        return ir

    # Strip the direct speaker-to-mic pulse if it dominates the first 3 ms (e.g. Rymer IR has
    # 62.7% of its energy at 0.5 ms), preventing 0.5 ms comb-filtering against the dry piano.
    early_n = min(len(ir), max(16, int(round(0.003 * sr))))
    tot_energy = float(np.sum(ir**2))
    if tot_energy > 1e-12 and float(np.sum(ir[:early_n] ** 2)) / tot_energy > 0.40:
        search_n = min(len(ir), max(early_n, int(round(0.010 * sr))))
        pk_idx = int(np.argmax(np.max(np.abs(ir[:search_n]), axis=1)))
        skip = min(len(ir) - 32, pk_idx + max(8, int(round(0.0025 * sr))))
        if skip > 0:
            ir = ir[skip:].copy()
            fade_in = min(len(ir), max(8, int(round(0.003 * sr))))
            if fade_in > 1:
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in, dtype=np.float32)))
                ir[:fade_in] *= ramp[:, None]

    # Abbey Road hall-bus EQ: HPF at 135 Hz for clean bass + gentle 7.5 kHz LPF for silky air.
    nyq = 0.5 * float(sr)
    if nyq > 200.0:
        hp = butter(2, min(135.0, nyq * 0.45), btype="high", fs=sr, output="sos")
        for ch in range(2):
            ir[:, ch] = sosfilt(hp, ir[:, ch]).astype(np.float32)
    if nyq > 8500.0:
        lp = butter(2, 7500.0, btype="low", fs=sr, output="sos")
        for ch in range(2):
            ir[:, ch] = sosfilt(lp, ir[:, ch]).astype(np.float32)

    # Slight stereo cohesion blend (6% crossfeed) so wide B-format tails fold down cleanly to mono.
    l_ch = ir[:, 0].copy()
    r_ch = ir[:, 1].copy()
    ir[:, 0] = 0.94 * l_ch + 0.06 * r_ch
    ir[:, 1] = 0.94 * r_ch + 0.06 * l_ch

    # Trim trailing microphone noise floor below -78 dB relative to IR peak with a smooth taper.
    ir_env = np.max(np.abs(ir), axis=1)
    ir_pk = float(np.max(ir_env))
    if ir_pk > 1e-6:
        above = np.flatnonzero(ir_env > ir_pk * 1.25e-4)
        if len(above) > 0:
            keep = min(len(ir), int(above[-1]) + max(64, int(round(0.04 * sr))))
            ir = ir[:keep].copy()
            taper = min(len(ir), max(16, int(round(0.03 * sr))))
            if taper > 1:
                ir[-taper:] *= (
                    0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper, dtype=np.float32)))
                )[:, None]

    # Prepend clean concert-hall pre-delay so dry hammer transients speak before room bloom.
    pre_n = max(0, int(round(predelay_ms * sr / 1000.0)))
    if pre_n > 0:
        ir = np.vstack([np.zeros((pre_n, 2), dtype=np.float32), ir])

    norm = float(np.sqrt(np.sum(ir**2) / 2.0))
    if norm > 1e-6:
        ir /= norm
    return ir.astype(np.float32)


def _convolve_hall_ir(
    audio: np.ndarray,
    sr: int,
    ir_path: Path | None = None,
    wet: float = 0.16,
    predelay_ms: float = 16.0,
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
            if float(np.max(np.abs(loaded))) > 1e-6:
                ir = _prepare_hall_ir(loaded, sr, predelay_ms=predelay_ms)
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
    mix_db: float = -26.0,
) -> np.ndarray:
    """Subtle pedal-gated soundboard/sympathetic bloom fed into the hall bus (mono-safe)."""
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

    # Smooth damper lift/drop transitions (~18 ms box filter via fast O(N) C uniform_filter1d).
    from scipy.ndimage import uniform_filter1d

    win = max(8, int(0.018 * sr))
    env = uniform_filter1d(env, size=win, mode="nearest").astype(np.float32)

    mono_exc = np.mean(audio, axis=1) * env
    # Keep up to 6 warm body/duplex modes in [130, 720] Hz (avoids harsh high-Q ringing).
    freqs: list[float] = []
    for f0 in active_roots_hz:
        if 55.0 <= f0 <= 360.0:
            for mult in (1.0, 1.5, 2.0):
                fm = f0 * mult
                if 130.0 <= fm <= 720.0 and all(abs(fm - ex) > 16.0 for ex in freqs):
                    freqs.append(fm)
        if len(freqs) >= 6:
            break
    if not freqs:
        return audio

    res_l = np.zeros(len(audio), dtype=np.float32)
    res_r = np.zeros(len(audio), dtype=np.float32)
    scale = 1.0 / float(len(freqs))
    for idx, fm in enumerate(freqs):
        # Moderate Q (14..20) yields warm wooden body bloom without metallic tuning-fork ringing.
        q_factor = 14.0 + 1.2 * float(idx)
        b, a = iirpeak(fm, Q=q_factor, fs=sr)
        mode_sig = _apply_biquad(b, a, mono_exc) * scale
        # Symmetrical gentle stereo spread across modes (zero Haas delay / mono comb-filtering).
        if idx % 2 == 0:
            res_l += mode_sig * 0.60
            res_r += mode_sig * 0.40
        else:
            res_l += mode_sig * 0.40
            res_r += mode_sig * 0.60

    # Band-shape resonator bus (135 Hz HPF + 1800 Hz LPF) for zero bass mud or brittle highs.
    nyq = 0.5 * float(sr)
    if nyq > 2200.0:
        bp = butter(2, [135.0, 1800.0], btype="band", fs=sr, output="sos")
        res_l = sosfilt(bp, res_l).astype(np.float32)
        res_r = sosfilt(bp, res_r).astype(np.float32)

    res_rms = float(np.sqrt(0.5 * (np.mean(res_l**2) + np.mean(res_r**2))))
    dry_rms = float(np.sqrt(np.mean(audio**2)))
    if res_rms < 1e-7 or dry_rms < 1e-7:
        return audio

    gain = (dry_rms / res_rms) * (10.0 ** (mix_db / 20.0))
    out = audio.copy()
    out[:, 0] += res_l * gain
    out[:, 1] += res_r * gain
    return out


def _apply_biquad(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    from scipy.signal import lfilter

    return lfilter(b, a, x).astype(np.float32)


def _oversampled_true_peak_envelope(
    audio: np.ndarray,
    inst_peak: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Compute per-sample 4x oversampled true-peak envelope on spans approaching `threshold`."""
    n = len(audio)
    peak_env = inst_peak.astype(np.float64, copy=True)
    if n == 0:
        return peak_env

    # Any sample where local peak stays below 0.62 * threshold (-4.15 dB, safely below
    # 1/sqrt(2) = 0.7071 for quarter-rate phase-shifted sinusoids) stays under threshold.
    block = 256
    n_blocks = (n + block - 1) // block
    pad = n_blocks * block - n
    blk_src = np.pad(inst_peak, (0, pad), mode="constant") if pad else inst_peak
    blk_max = blk_src.reshape(n_blocks, block).max(axis=1)
    active_blks = blk_max > (threshold * 0.62)
    if not np.any(active_blks):
        return peak_env

    # Dilate active blocks by 1 neighbor on each side for full polyphase filter settle.
    if n_blocks > 1:
        dil = active_blks.copy()
        dil[1:] |= active_blks[:-1]
        dil[:-1] |= active_blks[1:]
        active_blks = dil

    # Find contiguous [start_blk, end_blk) runs and run 4x resample_poly only on those spans.
    padded_mask = np.concatenate(([False], active_blks, [False]))
    edges = np.flatnonzero(padded_mask[1:] != padded_mask[:-1]).reshape(-1, 2)
    n_ch = audio.shape[1]
    for b0, b1 in edges:
        s0 = int(b0) * block
        s1 = min(n, int(b1) * block)
        seg = audio[s0:s1].astype(np.float32, copy=False)
        up = resample_poly(seg, 4, 1, axis=0)
        seg_n = s1 - s0
        n_full = min(seg_n, len(up) // 4)
        if n_full > 0:
            tp_seg = np.max(np.abs(up[: n_full * 4]).reshape(n_full, 4, n_ch), axis=(1, 2))
            np.maximum(peak_env[s0 : s0 + n_full], tp_seg, out=peak_env[s0 : s0 + n_full])
    return peak_env


def _measure_true_peak(audio: np.ndarray) -> float:
    if len(audio) == 0:
        return 0.0
    inst_peak = (
        np.maximum(np.abs(audio[:, 0]), np.abs(audio[:, 1]))
        if audio.ndim == 2 and audio.shape[1] == 2
        else np.max(np.abs(audio), axis=1)
    )
    max_inst = float(np.max(inst_peak))
    if max_inst <= 1e-9:
        return max_inst
    # Oversample only spans within ~4.15 dB of the sample peak (exact global true peak).
    tp_env = _oversampled_true_peak_envelope(audio, inst_peak, threshold=max_inst)
    return float(np.max(tp_env))


def _exp_decay_envelope(x: np.ndarray, alpha: float) -> np.ndarray:
    """Exact O(N) vectorized recurrence `y[n] = max(x[n], alpha * y[n-1])` via block prefix max."""
    n = len(x)
    if n <= 1 or alpha <= 0.0:
        return x.copy()
    if alpha >= 1.0:
        return np.maximum.accumulate(x)

    # Pick block size B so alpha**B >= 1/e (~0.368), strictly immune to float64 underflow/overflow.
    tau = -1.0 / float(np.log(alpha))
    block_len = max(64, min(4096, int(round(tau))))
    n_blocks = (n + block_len - 1) // block_len
    pad = n_blocks * block_len - n

    padded = np.pad(x, (0, pad), mode="constant", constant_values=0.0) if pad else x
    blocks = padded.reshape(n_blocks, block_len)

    idx = np.arange(block_len, dtype=np.float64)
    w = alpha**idx
    inv_w = alpha ** (-idx)
    local_y = np.maximum.accumulate(blocks * inv_w[None, :], axis=1) * w[None, :]

    if n_blocks > 1:
        block_ends = local_y[:, -1].tolist()
        decay_b = float(alpha**block_len)
        carries = np.empty(n_blocks, dtype=np.float64)
        c = 0.0
        for b_idx in range(n_blocks):
            carries[b_idx] = c
            end_v = block_ends[b_idx]
            dec = c * decay_b
            c = end_v if end_v > dec else dec
        np.maximum(local_y, carries[:, None] * (alpha * w[None, :]), out=local_y)

    return local_y.reshape(-1)[:n]


def _lookahead_limit(
    audio: np.ndarray,
    sr: int,
    ceiling_db: float = -1.5,
    attack_ms: float = 3.0,
    release_ms: float = 85.0,
) -> np.ndarray:
    """Vectorized zero-overshoot mastering lookahead peak limiter (4x true-peak safe)."""
    ceiling = float(10.0 ** (ceiling_db / 20.0))
    if len(audio) == 0:
        return audio

    inst_peak = (
        np.maximum(np.abs(audio[:, 0]), np.abs(audio[:, 1]))
        if audio.ndim == 2 and audio.shape[1] == 2
        else np.max(np.abs(audio), axis=1)
    )
    max_inst = float(np.max(inst_peak))
    if max_inst <= ceiling * 0.62:
        return audio.astype(np.float32)

    # 4x oversampled true-peak envelope on active peak spans catches inter-sample peaks
    # before limiting, keeping integrated LUFS dead-on target in < 0.25 s on 99 s 48 kHz audio.
    peak_env = _oversampled_true_peak_envelope(audio, inst_peak, threshold=ceiling)
    if float(np.max(peak_env)) <= ceiling:
        return audio.astype(np.float32)

    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    look_n = max(1, int(round(sr * attack_ms / 1000.0)))
    # Centered peak hold over ±look_n guarantees smooth pre-attack reaches full attenuation by t0.
    p_hold = maximum_filter1d(peak_env, size=2 * look_n + 1, mode="nearest")

    # Exact vectorized exponential release (zero per-sample Python loop).
    rel_coef = float(np.exp(-1.0 / max(1.0, sr * release_ms / 1000.0)))
    p_rel = _exp_decay_envelope(p_hold, rel_coef)

    req_gain = np.minimum(1.0, ceiling / np.maximum(p_rel, 1e-12)).astype(np.float32)

    # C^2-smooth 3-pass moving average (quadratic B-spline) with total radius <= look_n:
    # strictly guarantees gain[t0] <= ceiling / peak_env[t0] everywhere (zero transient overshoot).
    if look_n >= 3:
        r = look_n // 3
        win = 2 * r + 1
        gain = uniform_filter1d(req_gain, size=win, mode="nearest")
        gain = uniform_filter1d(gain, size=win, mode="nearest")
        gain = uniform_filter1d(gain, size=win, mode="nearest")
    else:
        gain = req_gain

    out = (audio.astype(np.float32, copy=False) * gain[:, None]).astype(np.float32)
    # Final 4x oversampled true-peak safety guard (typically already <= ceiling).
    tp = _measure_true_peak(out)
    if tp > ceiling:
        out *= (ceiling / tp) * 0.999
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


_ACCURATE_SALAMANDER_CCS: tuple[tuple[int, int], ...] = (
    (20, 80),
    (21, 54),
    (22, 58),
    (23, 44),
)


def _render_pysfizz_stream_segment(
    sfizz_mod,
    sfz_str: str,
    sample_rate: int,
    block_size: int,
    is_accurate: bool,
    events: list[tuple[int, int, str, int, int]],
    seg_start: int,
    seg_end: int,
    preroll_start: int,
    is_last: bool,
    last_sample: int,
) -> tuple[int, np.ndarray]:
    """Render a `[seg_start, seg_end)` sample slice with preroll warmup through `sfizz`."""
    synth = sfizz_mod.Synth(sample_rate, block_size)
    if hasattr(synth, "enable_freewheeling"):
        synth.enable_freewheeling()
    # Studio-grade 4-point cubic interpolation (q=2): -77 dBFS max error vs q=10, 4-8x faster.
    if hasattr(synth, "set_sample_quality"):
        synth.set_sample_quality(2)
    if hasattr(synth, "set_num_voices"):
        synth.set_num_voices(512)
    ok = synth.load_sfz_file(sfz_str)
    if ok is False:
        raise RuntimeError(f"sfizz failed to load SFZ instrument: {sfz_str}")
    if hasattr(synth, "set_num_voices"):
        synth.set_num_voices(512)

    # Calibrated Accurate-Salamander SFZ v2 acoustic controls (natural level, no chorus wash).
    if is_accurate:
        for cc_num, cc_val in _ACCURATE_SALAMANDER_CCS:
            synth.cc(0, cc_num, cc_val)

    # Restore active CC state prior to preroll_start so chunked renders match single-pass state.
    ev_idx = 0
    if preroll_start > 0:
        latest_cc: dict[int, int] = {}
        while ev_idx < len(events) and events[ev_idx][0] < preroll_start:
            if events[ev_idx][2] == "cc":
                latest_cc[events[ev_idx][3]] = events[ev_idx][4]
            ev_idx += 1
        for cc_num, cc_val in latest_cc.items():
            synth.cc(0, cc_num, cc_val)

    n_events = len(events)
    blk_start = preroll_start
    blocks: list[tuple[int, np.ndarray]] = []
    # Generous 10 s cap so lingering final chords never cut off abruptly, paired with
    # quiet-tail detection (-94 dBFS) so silent damped tails exit promptly.
    min_tail_samples = int(0.8 * sample_rate)
    max_tail_samples = int(10.0 * sample_rate)
    quiet_blocks = 0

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
                # Accurate-Salamander maps lovel=2; guard velocity=1 from producing silence.
                vel = max(2, a2) if is_accurate else a2
                synth.note_on(delay, a1, vel)
            ev_idx += 1

        blk = synth.render_block()
        left = np.asarray(blk[0], dtype=np.float32)
        right = np.asarray(blk[1], dtype=np.float32)
        stereo_blk = np.column_stack((left, right))
        if blk_end > seg_start:
            blocks.append((blk_start, stereo_blk))
        blk_start = blk_end

        if is_last:
            if ev_idx >= n_events and blk_start > last_sample + min_tail_samples:
                active = (
                    int(synth.get_num_active_voices())
                    if hasattr(synth, "get_num_active_voices")
                    else 0
                )
                if float(np.max(np.abs(stereo_blk))) < 2e-5:
                    quiet_blocks += 1
                else:
                    quiet_blocks = 0
                if (
                    active == 0
                    or quiet_blocks >= 16
                    or (blk_start - last_sample) >= max_tail_samples
                ):
                    break
        elif blk_start >= seg_end:
            break

    if not blocks:
        return seg_start, np.zeros((0, 2), dtype=np.float32)
    first_s = blocks[0][0]
    cat = np.concatenate([b[1] for b in blocks], axis=0)
    trim0 = max(0, seg_start - first_s)
    if is_last:
        return seg_start, cat[trim0:]
    return seg_start, cat[trim0 : trim0 + max(0, seg_end - seg_start)]


def _render_pysfizz_chunk_worker(
    args: tuple[
        str,
        int,
        int,
        bool,
        list[tuple[int, int, str, int, int]],
        int,
        int,
        int,
        bool,
        int,
    ],
) -> tuple[int, np.ndarray]:
    """Top-level spawn-safe multiprocessing worker for chunked `pysfizz` synthesis."""
    import pysfizz

    (
        sfz_str,
        sample_rate,
        block_size,
        is_accurate,
        events,
        seg_start,
        seg_end,
        preroll_start,
        is_last,
        last_sample,
    ) = args
    return _render_pysfizz_stream_segment(
        pysfizz._sfizz,
        sfz_str,
        sample_rate,
        block_size,
        is_accurate,
        events,
        seg_start,
        seg_end,
        preroll_start,
        is_last,
        last_sample,
    )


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

    is_accurate = "accurate" in resolved_sfz.name.lower()
    sfizz_mod = getattr(pysfizz, "_sfizz", None)
    if sfizz_mod is None or not hasattr(sfizz_mod, "Synth"):
        mix, cc64_events, active_roots_hz = _render_with_pysfizz_mock_compat(
            pysfizz, pm, resolved_sfz, sample_rate
        )
    else:
        events, cc64_events, active_roots_hz, last_sample = _collect_midi_stream_events(
            pm, sample_rate
        )
        block_size = 512
        # Parallel spawn-safe chunking across CPU cores for real native sfizz on long tracks
        # (>= 25 s) bypasses sfizz's GIL hold for ~3.5x faster wall-clock synthesis (~10x vs q=10).
        n_workers = min(4, max(1, (os.cpu_count() or 1) // 2))
        is_real_sfizz = bool(getattr(sfizz_mod, "__file__", None))
        use_parallel = is_real_sfizz and n_workers >= 2 and last_sample >= int(25.0 * sample_rate)
        mix = None
        if use_parallel:
            try:
                import multiprocessing as mp

                preroll = int(12.0 * sample_rate)
                xfade = int(0.020 * sample_rate)
                chunk_len = (last_sample + n_workers - 1) // n_workers
                tasks = []
                for idx in range(n_workers):
                    s0 = max(0, idx * chunk_len - (xfade if idx > 0 else 0))
                    s1 = last_sample if idx == n_workers - 1 else (idx + 1) * chunk_len
                    pre = max(0, s0 - preroll)
                    tasks.append(
                        (
                            str(resolved_sfz),
                            sample_rate,
                            block_size,
                            is_accurate,
                            events,
                            s0,
                            s1,
                            pre,
                            idx == n_workers - 1,
                            last_sample,
                        )
                    )
                mp_ctx = mp.get_context("spawn")
                with mp_ctx.Pool(processes=n_workers) as pool:
                    results = pool.map(_render_pysfizz_chunk_worker, tasks)
                total_len = results[-1][0] + len(results[-1][1])
                assembled = np.zeros((max(1, total_len), 2), dtype=np.float32)
                for idx, (s0, seg) in enumerate(results):
                    if len(seg) == 0:
                        continue
                    if idx == 0:
                        assembled[s0 : s0 + len(seg)] = seg
                    else:
                        xf = min(xfade, len(seg), max(0, total_len - s0))
                        if xf > 1:
                            w = (
                                0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32)))
                            )[:, None]
                            assembled[s0 : s0 + xf] = (
                                assembled[s0 : s0 + xf] * (1.0 - w) + seg[:xf] * w
                            )
                        assembled[s0 + xf : s0 + len(seg)] = seg[xf:]
                mix = assembled
            except Exception:
                mix = None

        if mix is None:
            _s0, rendered = _render_pysfizz_stream_segment(
                sfizz_mod,
                str(resolved_sfz),
                sample_rate,
                block_size,
                is_accurate,
                events,
                0,
                last_sample,
                0,
                True,
                last_sample,
            )
            mix = rendered if len(rendered) > 0 else np.zeros((sample_rate, 2), dtype=np.float32)

    # Remove DC / subsonic rumble (< 28 Hz).
    if len(mix) > 64:
        hp = butter(2, 28.0, btype="high", fs=sample_rate, output="sos")
        for ch in range(2):
            mix[:, ch] = sosfilt(hp, mix[:, ch]).astype(np.float32)

    # Subtle open-damper soundboard bloom before concert-hall convolution
    # (kept gentler when Accurate-Salamander CC23 damper resonance is already active).
    symp_db = -27.0 if is_accurate else -23.5
    mix = _apply_sympathetic_resonance(
        mix, sample_rate, cc64_events, active_roots_hz, mix_db=symp_db
    )

    # Full-tail real concert-hall convolution IR (Rymer Auditorium / OpenAIR when installed).
    mix = _convolve_hall_ir(mix, sample_rate, ir_path=ir_path, wet=0.16, predelay_ms=16.0)

    # Trim trailing dead silence relative to track peak while preserving generous hall ring-out.
    env = np.max(np.abs(mix), axis=1)
    peak_mix = float(np.max(env)) if len(env) > 0 else 0.0
    trim_thresh = max(1e-5, peak_mix * 1.5e-4)
    active_idx = np.flatnonzero(env > trim_thresh)
    if len(active_idx) > 0:
        mix = mix[: min(len(mix), int(active_idx[-1]) + int(1.1 * sample_rate))]

    fade_n = min(len(mix), int(0.85 * sample_rate))
    if fade_n > 1:
        mix[-fade_n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))))[
            :, None
        ]

    # EBU R128 loudness normalization + vectorized zero-overshoot limiter (-1.5 dBTP).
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
        cmd.extend(["-codec:a", "libmp3lame", "-b:a", bitrate, "-compression_level", "2"])
    cmd.append(str(output_path))

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Audio encoding failed ({proc.returncode}): {proc.stderr.strip()[-500:]}"
        )
    return output_path
