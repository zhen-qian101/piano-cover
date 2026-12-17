"""Optional RTX 5090 neural expressive performance blend via `SyMuPe/PianoFlow-base`.

Strictly lazy-imported: importing `piano_cover` or running offline tests never requires
`symupe` or `torch`. Note: `SyMuPe/PianoFlow-base` weights are CC-BY-NC-SA 4.0 (non-commercial).
"""

from __future__ import annotations

import gc
import tempfile
from collections import defaultdict
from pathlib import Path

from piano_cover.arrange.composer import _clamp_rh_span_keeping_vocal
from piano_cover.arrange.express import _ensure_no_same_pitch_overlap
from piano_cover.arrange.hands import enforce_hand_span, group_onset_clusters
from piano_cover.models import NoteEvent, PianoArrangement
from piano_cover.render.midi import write_midi


def _pair_same_pitch_events(
    base_starts: list[float],
    perf_events: list[tuple[float, float, int]],
    max_dt: float = 0.35,
) -> list[tuple[int, tuple[float, float, int]]]:
    """Match sorted base notes to sorted performed notes 1-to-1 within `max_dt`."""
    if not base_starts or not perf_events:
        return []
    if len(base_starts) == len(perf_events) and all(
        abs(p[0] - b) <= max_dt for b, p in zip(base_starts, perf_events, strict=True)
    ):
        return list(enumerate(perf_events))
    pairs: list[tuple[int, tuple[float, float, int]]] = []
    p_idx = 0
    n_perf = len(perf_events)
    for b_idx, b_st in enumerate(base_starts):
        while p_idx + 1 < n_perf and (
            perf_events[p_idx + 1][0] <= b_st
            or abs(perf_events[p_idx + 1][0] - b_st) < abs(perf_events[p_idx][0] - b_st)
        ):
            p_idx += 1
        if p_idx < n_perf and abs(perf_events[p_idx][0] - b_st) <= max_dt:
            pairs.append((b_idx, perf_events[p_idx]))
            p_idx += 1
    return pairs


def _match_and_blend_notes(
    base_notes: list[NoteEvent],
    perf_notes: list[tuple[int, float, float, int]],
    alpha: float,
    min_vel: int = 28,
    max_vel: int = 122,
) -> tuple[list[NoteEvent], int]:
    """Match neural-performed notes 1-to-1 by pitch order and blend deltas smoothly."""
    by_pitch: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    for pitch, st, en, vel in sorted(perf_notes, key=lambda x: (x[0], x[1])):
        by_pitch[pitch].append((st, en, vel))

    base_by_pitch: dict[int, list[int]] = defaultdict(list)
    for idx, n in enumerate(base_notes):
        base_by_pitch[n.pitch].append(idx)

    blended = list(base_notes)
    matched = 0
    for pitch, idxs in base_by_pitch.items():
        idxs_sorted = sorted(idxs, key=lambda i: base_notes[i].start)
        p_list = by_pitch.get(pitch, [])
        pairs = _pair_same_pitch_events([base_notes[i].start for i in idxs_sorted], p_list)
        for local_idx, (pst, pen, pvel) in pairs:
            i = idxs_sorted[local_idx]
            bn = base_notes[i]
            # Clamp neural timing shift to ±120 ms so pop vocal groove never drifts wildly.
            d_st = max(-0.12, min(0.12, pst - bn.start))
            d_en = max(-0.15, min(0.15, pen - bn.end))
            st_new = max(0.0, bn.start + alpha * d_st)
            en_new = max(st_new + 0.05, bn.end + alpha * d_en)
            vel_new = int(
                round(max(min_vel, min(max_vel, (1.0 - alpha) * bn.velocity + alpha * pvel)))
            )
            blended[i] = bn.model_copy(update={"start": st_new, "end": en_new, "velocity": vel_new})
            matched += 1
    return blended, matched


def apply_symupe_pianoflow(
    arrangement: PianoArrangement,
    alpha_vocal: float = 0.25,
    alpha_accomp: float = 0.50,
    cfm_steps: int = 12,
    seed: int = 23,
    device: str = "auto",
) -> tuple[PianoArrangement, dict[str, object]]:
    """Optionally blend `SyMuPe/PianoFlow-base` expressive dynamics/timing under vocal lock.

    Returns `(updated_arrangement, stats)`. On missing deps or inference failure, returns the
    input arrangement unchanged with `{"applied": False, "reason": ...}`.
    """
    try:
        import pretty_midi
        import torch
        from symupe import AutoGenerator
    except Exception as exc:
        return arrangement, {"applied": False, "reason": f"symupe unavailable: {exc}"}

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    generator = None
    try:
        with tempfile.TemporaryDirectory(prefix="pc_symupe_") as td:
            in_mid = Path(td) / "score_in.mid"
            write_midi(arrangement, in_mid)
            generator = AutoGenerator.from_pretrained(
                "SyMuPe/PianoFlow-base", device=torch.device(dev_str)
            )
            results = generator.perform_score(
                str(in_mid),
                use_score_context=True,
                num_samples=1,
                cfm_steps=cfm_steps,
                seed=seed,
                show_progress=False,
            )
            if not results:
                return arrangement, {"applied": False, "reason": "empty PianoFlow result"}
            perf_obj = results[0].perf_midi
            out_mid = Path(td) / "perf_out.mid"
            perf_obj.dump_midi(str(out_mid))
            pm = pretty_midi.PrettyMIDI(str(out_mid))
    except Exception as exc:
        return arrangement, {"applied": False, "reason": f"PianoFlow inference failed: {exc}"}
    finally:
        if generator is not None:
            del generator
        gc.collect()
        if dev_str == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_perf = [
        (int(n.pitch), float(n.start), float(n.end), int(n.velocity))
        for inst in pm.instruments
        if not inst.is_drum
        for n in inst.notes
    ]
    if not all_perf:
        return arrangement, {"applied": False, "reason": "PianoFlow produced 0 notes"}

    # Combine RH & LH temporarily to match pitch-ordered note pools cleanly.
    n_rh = len(arrangement.rh_notes)
    combined = [*arrangement.rh_notes, *arrangement.lh_notes]
    by_pitch_perf: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    for pitch, st, en, vel in sorted(all_perf, key=lambda x: (x[0], x[1])):
        by_pitch_perf[pitch].append((st, en, vel))

    by_pitch_base: dict[int, list[int]] = defaultdict(list)
    for idx, n in enumerate(combined):
        by_pitch_base[n.pitch].append(idx)

    updated = list(combined)
    matched = 0
    for pitch, idxs in by_pitch_base.items():
        idxs_sorted = sorted(idxs, key=lambda i: combined[i].start)
        p_list = by_pitch_perf.get(pitch, [])
        pairs = _pair_same_pitch_events([combined[i].start for i in idxs_sorted], p_list)
        for local_idx, (pst, pen, pvel) in pairs:
            i = idxs_sorted[local_idx]
            bn = combined[i]
            is_vocal = bn.voice == "vocal_lead"
            a = alpha_vocal if is_vocal else alpha_accomp
            d_st = max(
                -0.08 if is_vocal else -0.11, min(0.08 if is_vocal else 0.11, pst - bn.start)
            )
            d_en = max(-0.10, min(0.12, pen - bn.end))
            st_new = max(0.0, bn.start + a * d_st)
            en_new = max(st_new + 0.05, bn.end + a * d_en)
            vel_cap = 120 if is_vocal else 78
            vel_floor = 44 if is_vocal else 28
            vel_new = int(round(max(vel_floor, min(vel_cap, (1.0 - a) * bn.velocity + a * pvel))))
            updated[i] = bn.model_copy(update={"start": st_new, "end": en_new, "velocity": vel_new})
            matched += 1

    rh_out = updated[:n_rh]
    lh_out = updated[n_rh:]

    # Re-enforce vocal standout margin >= 20 and zero same-pitch overlaps.
    v_only = [n for n in rh_out if n.voice == "vocal_lead"]
    for pool in (rh_out, lh_out):
        for i, n in enumerate(pool):
            if n.voice == "vocal_lead":
                continue
            ov = [v.velocity for v in v_only if v.end > n.start - 0.02 and v.start < n.end + 0.02]
            if ov and n.velocity > max(26, min(ov) - 20):
                pool[i] = n.model_copy(update={"velocity": max(26, min(ov) - 20)})

    rh_clean = rh_out
    lh_clean = lh_out
    for _pass in range(3):
        rh_clean = _ensure_no_same_pitch_overlap(
            _clamp_rh_span_keeping_vocal(rh_clean, max_span=12), min_gap_sec=0.025
        )
        lh_clean = _ensure_no_same_pitch_overlap(
            enforce_hand_span(lh_clean, max_span=12, keep_top=False), min_gap_sec=0.025
        )
        rh_ok = all(
            max(n.pitch for n in c) - min(n.pitch for n in c) <= 12
            for c in group_onset_clusters(rh_clean)
        )
        lh_ok = all(
            max(n.pitch for n in c) - min(n.pitch for n in c) <= 12
            for c in group_onset_clusters(lh_clean)
        )
        if rh_ok and lh_ok:
            break

    out_arr = arrangement.model_copy(update={"rh_notes": rh_clean, "lh_notes": lh_clean})
    return out_arr, {
        "applied": matched > 0,
        "model": "SyMuPe/PianoFlow-base",
        "matched_notes": matched,
        "total_notes": len(combined),
        "match_ratio": round(matched / max(1, len(combined)), 3),
        "device": dev_str,
    }
