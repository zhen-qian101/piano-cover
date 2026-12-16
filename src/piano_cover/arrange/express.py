"""KTH expressive piano performance engine (melody lead, rubato, chord rolling, half-pedal)."""

from __future__ import annotations

import math

import numpy as np

from piano_cover.arrange.composer import detect_vocal_phrases
from piano_cover.arrange.hands import group_onset_clusters
from piano_cover.models import (
    ArrangementBlueprint,
    NoteEvent,
    PedalEvent,
    PianoArrangement,
    VocalPhrase,
)


def _dynamic_center(dyn: str) -> float:
    return {
        "pp": 66.0,
        "p": 78.0,
        "mp": 88.0,
        "mf": 98.0,
        "f": 108.0,
        "ff": 118.0,
    }.get(dyn.lower(), 96.0)


def _ensure_no_same_pitch_overlap(
    notes: list[NoteEvent], min_gap_sec: float = 0.025
) -> list[NoteEvent]:
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    last_by_pitch: dict[int, int] = {}
    out: list[NoteEvent] = []
    for n in ordered:
        prev_idx = last_by_pitch.get(n.pitch)
        cur = n
        if prev_idx is not None:
            prev = out[prev_idx]
            if prev.end > cur.start - min_gap_sec:
                trimmed = max(prev.start + 0.03, cur.start - min_gap_sec)
                out[prev_idx] = prev.model_copy(update={"end": trimmed})
                if cur.start < out[prev_idx].end + min_gap_sec:
                    st_new = out[prev_idx].end + min_gap_sec
                    cur = cur.model_copy(
                        update={"start": st_new, "end": max(st_new + 0.04, cur.end)}
                    )
        last_by_pitch[cur.pitch] = len(out)
        out.append(cur)
    return sorted(out, key=lambda n: (n.start, n.pitch))


def _apply_rubato_warp(t: float, phrases: list[VocalPhrase], max_pct: float = 0.04) -> float:
    """Apply smooth phrase-arch rubato warp returning expressed timestamp in seconds."""
    if not phrases or max_pct <= 0.0:
        return t
    offset = 0.0
    for ph in phrases:
        dur = max(0.5, ph.end - ph.start)
        if t <= ph.start:
            break
        if t < ph.end:
            u = (t - ph.start) / dur
            # Gentle push into phrase peak (negative early, subtle linger/ritardando near end).
            offset += max_pct * dur * 0.16 * math.sin(2.0 * math.pi * u)
            if u > 0.72:
                tail = (u - 0.72) / 0.28
                offset += max_pct * dur * 0.20 * (tail**2)
            break
        else:
            offset += max_pct * dur * 0.025  # tiny breathing space accumulating cleanly
    return max(0.0, t + offset)


def apply_kth_expression(
    arrangement: PianoArrangement,
    phrases: list[VocalPhrase] | None = None,
    blueprint: ArrangementBlueprint | None = None,
) -> tuple[PianoArrangement, dict[str, object]]:
    """Apply KTH musical expression rules while preserving locked vocal clarity."""
    beat_sec = 60.0 / max(20.0, arrangement.tempo_bpm)
    try:
        bpb = max(2, min(12, int(arrangement.time_signature.split("/")[0])))
    except Exception:
        bpb = 4
    bar_sec = beat_sec * bpb

    vocal_raw = [n for n in arrangement.rh_notes if n.voice == "vocal_lead"]
    if not vocal_raw and arrangement.rh_notes:
        # Fallback for untagged arrangements: treat highest note of each RH cluster as melody.
        for cl in group_onset_clusters(arrangement.rh_notes, tolerance_sec=0.032):
            top = max(cl, key=lambda n: n.pitch)
            vocal_raw.append(top)
    phrase_list = phrases or detect_vocal_phrases(
        vocal_raw, arrangement.tempo_bpm, arrangement.time_signature
    )

    sec_by_bar: dict[int, tuple[str, float, int]] = {}
    if blueprint and blueprint.sections:
        for sec in blueprint.sections:
            for b in range(sec.start_bar, sec.end_bar + 1):
                sec_by_bar[b] = (sec.dynamic, sec.rubato_pct, sec.pedal_depth)

    all_pitches = [n.pitch for n in vocal_raw] or [68]
    p_min, p_max = min(all_pitches), max(all_pitches)
    p_span = max(4.0, float(p_max - p_min))
    max_rub = max((v[1] for v in sec_by_bar.values()), default=0.024)
    max_rub = max(0.0, min(0.055, max_rub))

    def warp(t: float) -> float:
        return _apply_rubato_warp(t, phrase_list, max_pct=max_rub)

    def phrase_for(t: float) -> VocalPhrase | None:
        for ph in phrase_list:
            if ph.start - 0.05 <= t <= ph.end + 0.05:
                return ph
        return None

    # 1. Express vocal lead: wide phrase-arch velocity, breath pause trim, 20–26 ms melody lead.
    vocal_keys = {(int(round(n.start * 1000)), n.pitch) for n in vocal_raw}
    rng = np.random.default_rng(20261216)

    expressed_rh: list[NoteEvent] = []
    rh_harmony_pool: list[NoteEvent] = []
    for n in arrangement.rh_notes:
        is_vocal = n.voice == "vocal_lead" or (
            n.voice is None and (int(round(n.start * 1000)), n.pitch) in vocal_keys
        )
        if not is_vocal:
            rh_harmony_pool.append(n)
            continue

        bar_idx = int(max(0.0, n.start) / max(0.2, bar_sec))
        dyn_label, _, _ = sec_by_bar.get(bar_idx, ("mf", max_rub, 96))
        base_c = _dynamic_center(dyn_label)
        ph = phrase_for(n.start)
        arch = 0.0
        is_phrase_end = False
        if ph is not None:
            u = max(0.0, min(1.0, (n.start - ph.start) / max(0.2, ph.end - ph.start)))
            arch = 22.0 * math.sin(math.pi * u) - 10.0
            is_phrase_end = abs(n.end - ph.end) <= 0.12

        pitch_lift = 14.0 * ((n.pitch - p_min) / p_span - 0.45)
        pos_in_bar = (n.start % bar_sec) / max(1e-4, beat_sec)
        metric = 5.0 if pos_in_bar < 0.15 else (2.0 if abs(pos_in_bar - 2.0) < 0.15 else -2.5)
        vel = int(
            round(max(62.0, min(120.0, base_c + arch + pitch_lift + metric + rng.normal(0.0, 1.5))))
        )

        st_w = warp(n.start)
        en_w = max(st_w + 0.06, warp(n.end))
        if is_phrase_end:
            # Breath pause: trim phrase-final note 12% before rest.
            en_w = max(st_w + 0.08, st_w + 0.88 * (en_w - st_w))

        # Intentional melody lead: advance vocal attack 22 ms ahead of accompaniment downbeats.
        lead_shift = 0.022
        st_lead = max(0.0, st_w - lead_shift)
        en_lead = max(st_lead + 0.06, en_w - lead_shift * 0.5)
        expressed_rh.append(
            n.model_copy(
                update={
                    "start": st_lead,
                    "end": en_lead,
                    "velocity": vel,
                    "hand": "RH",
                    "voice": "vocal_lead",
                }
            )
        )

    # 2. Express RH inner harmony & rest fills (warmly tucked below vocal velocity).
    for cl in group_onset_clusters(rh_harmony_pool, tolerance_sec=0.032):
        ordered = sorted(cl, key=lambda x: x.pitch)
        roll_step = 0.024 / max(1, len(ordered)) if len(ordered) >= 2 else 0.0
        for idx, n in enumerate(ordered):
            st_w = warp(n.start) + idx * roll_step
            en_w = max(st_w + 0.05, warp(n.end))
            vel = int(round(max(32.0, min(68.0, n.velocity + rng.normal(0.0, 1.8)))))
            expressed_rh.append(n.model_copy(update={"start": st_w, "end": en_w, "velocity": vel}))

    # 3. Express LH accompaniment with gentle upward chord rolling (22–36 ms).
    expressed_lh: list[NoteEvent] = []
    for cl in group_onset_clusters(arrangement.lh_notes, tolerance_sec=0.032):
        ordered = sorted(cl, key=lambda x: x.pitch)
        span = ordered[-1].pitch - ordered[0].pitch if len(ordered) >= 2 else 0
        roll_total = 0.032 if (len(ordered) >= 3 or span >= 8) else 0.012
        step = roll_total / max(1, len(ordered) - 1) if len(ordered) >= 2 else 0.0
        for idx, n in enumerate(ordered):
            st_w = warp(n.start) + idx * step
            en_w = max(st_w + 0.05, warp(n.end))
            bar_idx = int(max(0.0, n.start) / max(0.2, bar_sec))
            dyn_label, _, _ = sec_by_bar.get(bar_idx, ("mp", max_rub, 96))
            d_shift = {"pp": -6, "p": -4, "mp": 0, "mf": 3, "f": 6, "ff": 9}.get(
                dyn_label.lower(), 0
            )
            bass_boost = 4 if (idx == 0 and n.pitch < 48) else 0
            vel = int(
                round(
                    max(30.0, min(78.0, n.velocity + d_shift + bass_boost + rng.normal(0.0, 2.0)))
                )
            )
            expressed_lh.append(
                n.model_copy(update={"start": st_w, "end": en_w, "velocity": vel, "hand": "LH"})
            )

    expressed_rh = _ensure_no_same_pitch_overlap(expressed_rh, min_gap_sec=0.025)
    expressed_lh = _ensure_no_same_pitch_overlap(expressed_lh, min_gap_sec=0.025)

    # 4. Continuous half-pedal CC64 aligned to warped chord boundaries.
    warped_chords = [
        c.model_copy(update={"start": warp(c.start), "end": max(warp(c.start) + 0.12, warp(c.end))})
        for c in arrangement.chords
    ]
    pedals: list[PedalEvent] = []
    for c in warped_chords:
        dur = c.end - c.start
        if dur <= 0.18:
            continue
        bar_idx = int(max(0.0, c.start) / max(0.2, bar_sec))
        _, _, sec_ped = sec_by_bar.get(bar_idx, ("mp", max_rub, 98))
        # Half-pedal (62–82) under busy vocal bars, lush full pedal (106–122) on open/chorus bars.
        v_inside = [
            v for v in expressed_rh if v.voice == "vocal_lead" and c.start <= v.start < c.end
        ]
        nps = len(v_inside) / max(0.2, dur)
        depth = (
            int(round(min(82, max(60, sec_ped * 0.72))))
            if nps >= 2.2
            else int(round(max(92, min(122, sec_ped))))
        )
        pedals.append(
            PedalEvent(start=c.start + 0.025, end=max(c.start + 0.12, c.end - 0.055), value=depth)
        )

    # Measure achieved expression metrics.
    v_out = [n for n in expressed_rh if n.voice == "vocal_lead"]
    v_vels = [n.velocity for n in v_out] or [90]
    leads_ms: list[float] = []
    for vn in v_out:
        near_lh = [ln.start for ln in expressed_lh if abs(ln.start - vn.start) <= 0.09]
        if near_lh:
            leads_ms.append((vn.start - min(near_lh, key=lambda t: abs(t - vn.start))) * 1000.0)
    # Effective bar durations measured between warped downbeats.
    n_bars = max(
        2,
        int(
            math.ceil(
                max((n.end for n in (*expressed_rh, *expressed_lh)), default=bar_sec) / bar_sec
            )
        ),
    )
    bar_durs_ms = [(warp((b + 1) * bar_sec) - warp(b * bar_sec)) * 1000.0 for b in range(n_bars)]

    expr_arr = PianoArrangement(
        metadata=arrangement.metadata,
        tempo_bpm=arrangement.tempo_bpm,
        time_signature=arrangement.time_signature,
        key_signature=arrangement.key_signature,
        rh_notes=expressed_rh,
        lh_notes=expressed_lh,
        chords=warped_chords,
        pedal_events=pedals,
    )
    stats: dict[str, object] = {
        "vocal_vel_std": round(float(np.std(v_vels)), 2),
        "vocal_vel_min": min(v_vels),
        "vocal_vel_max": max(v_vels),
        "median_melody_lead_ms": round(float(np.median(leads_ms)), 1) if leads_ms else 0.0,
        "bar_dur_std_ms": round(float(np.std(bar_durs_ms)), 1) if len(bar_durs_ms) > 1 else 0.0,
        "pedal_events": len(pedals),
    }
    return expr_arr, stats
