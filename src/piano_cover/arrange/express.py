"""Vocal-breath-locked expressive piano performance engine.

Implements:
- Strictly monotonic integrated tempo curve + true caesura / luftpause insertions `T(t)`.
- Actual `beat_times` bar lookup and per-section rubato/emotion directives.
- Vocal-RMS-blended dynamics with airy high-falsetto sensitivity (`pp` floor down to 44).
- Harmonic-tension & leap agogic hesitations (`25–65 ms`).
- Selective melody lead (only on simultaneous attacks) & selective chord arpeggiation.
- AR(1) `1/f` correlated human micro-timing & velocity drift.
- Duration-contrast articulation (legato stepwise overlap, crisp repeated-note release).
- True syncopated (legato) CC64 pedaling, flutter half-pedal dips, mandatory breath clears,
  and CC67 `una corda` soft pedal.
- Post-expression vocal-standout & playability invariant gate.
"""

from __future__ import annotations

import math

import numpy as np

from piano_cover.arrange.composer import _clamp_rh_span_keeping_vocal, detect_vocal_phrases
from piano_cover.arrange.hands import enforce_hand_span, group_onset_clusters
from piano_cover.arrange.textures import select_phrase_textures
from piano_cover.models import (
    ArrangementBlueprint,
    ArrangementStyle,
    ChordEvent,
    NoteEvent,
    PedalEvent,
    PianoArrangement,
    VocalPhrase,
)


def _dynamic_center(dyn: str) -> float:
    return {
        "ppp": 46.0,
        "pp": 54.0,
        "p": 68.0,
        "mp": 84.0,
        "mf": 96.0,
        "f": 108.0,
        "ff": 118.0,
    }.get(dyn.lower(), 94.0)


def _beats_per_bar(ts: str) -> int:
    try:
        return max(2, min(12, int(ts.split("/")[0])))
    except Exception:
        return 4


def _bar_beat_to_sec(
    bar: int,
    beat: float,
    beat_times: list[float] | None,
    beat_sec: float,
    bpb: int,
) -> float:
    idx_f = bar * bpb + beat
    if beat_times and len(beat_times) >= 2:
        idx = int(math.floor(idx_f))
        frac = idx_f - idx
        if 0 <= idx < len(beat_times) - 1:
            return float(beat_times[idx] + frac * (beat_times[idx + 1] - beat_times[idx]))
        if idx >= len(beat_times) - 1:
            step = float(beat_times[-1] - beat_times[-2])
            return float(beat_times[-1] + (idx_f - (len(beat_times) - 1)) * step)
    return max(0.0, idx_f * beat_sec)


def _bar_of_time(
    t: float,
    beat_times_arr: np.ndarray | None,
    bar_sec: float,
    bpb: int,
) -> int:
    if beat_times_arr is not None and beat_times_arr.size >= 2:
        idx = int(np.searchsorted(beat_times_arr, t, side="right")) - 1
        return max(0, idx // bpb)
    return int(max(0.0, t) / max(0.2, bar_sec))


def _ensure_no_same_pitch_overlap(
    notes: list[NoteEvent], min_gap_sec: float = 0.025
) -> list[NoteEvent]:
    ordered = sorted(
        notes,
        key=lambda n: (n.start, 0 if n.voice == "vocal_lead" else 1, n.pitch),
    )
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


def _is_dominant_or_tense(ch: ChordEvent) -> bool:
    q = ch.quality.lower()
    return q in ("7", "9", "7sus4", "dim", "m7b5", "aug") or "7" in q or "b" in q


def _ar1_sequence(
    n: int, rng: np.random.Generator, rho: float = 0.65, std: float = 1.0
) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    scale = std * math.sqrt(max(1e-6, 1.0 - rho * rho))
    prev = 0.0
    for i in range(n):
        prev = rho * prev + float(rng.normal(0.0, scale))
        out[i] = prev
    return out


class _MonotonicTimeMap:
    """Strictly monotonic integrated tempo curve + discrete caesura breath pauses."""

    def __init__(
        self,
        total_dur: float,
        phrases: list[VocalPhrase],
        chords: list[ChordEvent],
        vocal_notes: list[NoteEvent],
        sec_for_time,
        markers: list[tuple[float, str, float, float]],
        dt: float = 0.01,
    ) -> None:
        self.dt = dt
        self.t_max = max(1.0, total_dur + 2.0)
        n = int(math.ceil(self.t_max / dt)) + 2
        self.grid_t = np.arange(n, dtype=np.float64) * dt

        # tempo_scale > 1.0 pushes ahead; < 1.0 lingers (ritardando / agogic dwell).
        slow_factor = np.ones(n, dtype=np.float64)

        for ph in phrases:
            dur = max(0.4, ph.end - ph.start)
            mid_peak = (
                ph.peak_time
                if (ph.peak_time is not None and ph.start <= ph.peak_time <= ph.end)
                else (ph.start + 0.66 * dur)
            )
            i0 = max(0, int(ph.start / dt))
            i1 = min(n, int(ph.end / dt) + 1)
            if i1 <= i0:
                continue
            ts = self.grid_t[i0:i1]
            u = np.clip((ts - ph.start) / dur, 0.0, 1.0)
            u_pk = max(0.25, min(0.88, (mid_peak - ph.start) / dur))
            rub_pct = float(sec_for_time(ph.start)[1])
            rub_pct = max(0.0, min(0.08, rub_pct))
            # Asymmetric push toward actual phrase climax, gentle linger into release.
            push = np.where(
                u <= u_pk,
                np.sin(0.5 * math.pi * (u / max(0.05, u_pk))),
                np.cos(0.5 * math.pi * ((u - u_pk) / max(0.05, 1.0 - u_pk))),
            )
            # Early gentle forward motion (+rub_pct), late phrase-end broaden (-1.8*rub_pct).
            tail = np.clip((u - 0.68) / 0.32, 0.0, 1.0) ** 2
            local_rate = 1.0 + rub_pct * (0.65 * push - 1.8 * tail)
            slow_factor[i0:i1] *= 1.0 / np.clip(local_rate, 0.72, 1.25)

        # Harmonic-tension agogic dwell before V7->I / deceptive / tense resolutions.
        agogic_bumps: list[tuple[float, float]] = []
        for idx in range(len(chords) - 1):
            c_cur, c_nxt = chords[idx], chords[idx + 1]
            if _is_dominant_or_tense(c_cur) and c_nxt.start - c_cur.start >= 0.9:
                agogic_bumps.append((c_nxt.start, 0.042))
        # Ascending melodic leaps >= 7 semitones get subtle expressive anticipation.
        ordered_v = sorted(vocal_notes, key=lambda v: v.start)
        for idx in range(1, len(ordered_v)):
            prev_v, cur_v = ordered_v[idx - 1], ordered_v[idx]
            if cur_v.pitch - prev_v.pitch >= 7 and (cur_v.start - prev_v.end) < 0.35:
                agogic_bumps.append((cur_v.start, 0.032))

        for t_ev, extra_sec in agogic_bumps:
            # Spread Gaussian dwell across +/- 0.16s prior to arrival (strictly positive!).
            i0 = max(0, int((t_ev - 0.24) / dt))
            i1 = min(n, int((t_ev + 0.04) / dt) + 1)
            if i1 > i0:
                ts = self.grid_t[i0:i1]
                w = np.exp(-0.5 * ((ts - (t_ev - 0.06)) / 0.07) ** 2)
                w_sum = float(np.sum(w) * dt)
                if w_sum > 1e-6:
                    slow_factor[i0:i1] += (extra_sec / w_sum) * w

        # Explicit blueprint ritardando / agogic_hold markers.
        for t_m, kind, amount_ms, dur_sec in markers:
            amt = max(0.0, min(0.45, amount_ms / 1000.0))
            if kind in ("ritardando", "agogic_hold") and amt > 0.0:
                span = max(0.18, dur_sec)
                i0 = max(0, int(t_m / dt))
                i1 = min(n, int((t_m + span) / dt) + 1)
                if i1 > i0:
                    u = np.clip((self.grid_t[i0:i1] - t_m) / span, 0.0, 1.0)
                    profile = u if kind == "ritardando" else np.exp(-0.5 * ((u - 0.5) / 0.25) ** 2)
                    p_sum = float(np.sum(profile) * dt)
                    if p_sum > 1e-6:
                        slow_factor[i0:i1] += (amt / p_sum) * profile

        # Strictly positive derivative guarantees strict monotonicity everywhere!
        slow_factor = np.clip(slow_factor, 0.78, 1.75)
        cum = np.zeros(n, dtype=np.float64)
        cum[1:] = np.cumsum(0.5 * (slow_factor[:-1] + slow_factor[1:]) * dt)

        # True breath/caesura pause insertions (stepwise monotonic additions at phrase silences).
        self.caesuras: list[tuple[float, float]] = []
        used_times: list[float] = []
        # Explicit blueprint caesuras first.
        for t_m, kind, amount_ms, _dur_sec in markers:
            if kind == "caesura" and amount_ms > 0.0:
                pause_s = max(0.06, min(0.42, amount_ms / 1000.0))
                self.caesuras.append((max(0.01, t_m), pause_s))
                used_times.append(t_m)
        # Automatic breath pauses at phrase ends with genuine vocal rests (>= 0.45 s).
        for ph in phrases:
            if ph.breath_gap_sec >= 0.45 and not any(abs(ph.end - u) < 0.8 for u in used_times):
                pause_s = min(0.22, max(0.08, 0.10 + 0.06 * min(2.0, ph.breath_gap_sec - 0.45)))
                self.caesuras.append((ph.end + 0.02, pause_s))
                used_times.append(ph.end)
        self.caesuras.sort(key=lambda x: x[0])

        # Precompute cumulative step offsets at grid samples for fast exact mapping.
        self.base_cum = cum

    def __call__(self, t: float) -> float:
        t_c = max(0.0, float(t))
        if t_c >= self.t_max:
            mapped = float(self.base_cum[-1]) + (t_c - self.grid_t[-1])
        else:
            mapped = float(np.interp(t_c, self.grid_t, self.base_cum))
        for t_cut, pause_s in self.caesuras:
            if t_c > t_cut:
                mapped += pause_s
        return mapped


def apply_kth_expression(
    arrangement: PianoArrangement,
    phrases: list[VocalPhrase] | None = None,
    blueprint: ArrangementBlueprint | None = None,
    beat_times: list[float] | None = None,
) -> tuple[PianoArrangement, dict[str, object]]:
    """Apply vocal-breath-locked expressive performance rules with strict invariants."""
    beat_sec = 60.0 / max(20.0, arrangement.tempo_bpm)
    bpb = _beats_per_bar(arrangement.time_signature)
    bar_sec = beat_sec * bpb

    vocal_raw = [n for n in arrangement.rh_notes if n.voice == "vocal_lead"]
    if not vocal_raw and arrangement.rh_notes:
        for cl in group_onset_clusters(arrangement.rh_notes, tolerance_sec=0.032):
            vocal_raw.append(max(cl, key=lambda n: n.pitch))

    phrase_list = phrases or detect_vocal_phrases(
        vocal_raw, arrangement.tempo_bpm, arrangement.time_signature, beat_times=beat_times
    )

    beat_times_arr = (
        np.asarray(beat_times, dtype=np.float64) if (beat_times and len(beat_times) >= 2) else None
    )
    total_end = max(
        [n.end for n in (*arrangement.rh_notes, *arrangement.lh_notes)]
        + [c.end for c in arrangement.chords]
        + [bar_sec * 4]
    )
    total_bars = max(1, int(math.ceil(total_end / max(0.2, bar_sec))))

    # Per-bar section directives: (dynamic, rubato_pct, pedal_depth, emotion, una_corda).
    # Automatically derive dramaturgical section arcs when no explicit blueprint is supplied.
    active_sections = (
        list(blueprint.sections)
        if (blueprint and blueprint.sections)
        else select_phrase_textures(phrase_list, total_bars, ArrangementStyle.BALLAD)
    )
    sec_by_bar: dict[int, tuple[str, float, int, str, bool]] = {}
    for sec in active_sections:
        for b in range(sec.start_bar, sec.end_bar + 1):
            sec_by_bar[b] = (
                sec.dynamic,
                float(sec.rubato_pct),
                int(sec.pedal_depth),
                sec.emotion,
                bool(sec.una_corda),
            )

    def sec_for_time(t: float) -> tuple[str, float, int, str, bool]:
        b = _bar_of_time(t, beat_times_arr, bar_sec, bpb)
        return sec_by_bar.get(b, ("mf", 0.024, 98, "tender", False))

    # Resolve blueprint expressive markers into seconds.
    marker_events: list[tuple[float, str, float, float]] = []
    if blueprint and blueprint.expressive_markers:
        for mk in blueprint.expressive_markers:
            t_m = _bar_beat_to_sec(mk.bar, mk.beat, beat_times, beat_sec, bpb)
            marker_events.append(
                (t_m, mk.kind, float(mk.amount_ms), float(mk.dur_beats) * beat_sec)
            )

    dyn_markers = [
        (t_m, kind, amount_ms, dur_s)
        for t_m, kind, amount_ms, dur_s in marker_events
        if kind in ("crescendo", "diminuendo") and dur_s > 0.05
    ]

    def dyn_marker_vel_offset(t: float) -> float:
        delta = 0.0
        for t_m, kind, amount_ms, dur_s in dyn_markers:
            if t_m <= t <= t_m + dur_s:
                u = (t - t_m) / dur_s
                mag = max(4.0, min(18.0, amount_ms / 15.0)) if amount_ms > 0.0 else 10.0
                delta += (mag * u) if kind == "crescendo" else (-mag * u)
        return delta

    tmap = _MonotonicTimeMap(
        total_dur=total_end,
        phrases=phrase_list,
        chords=arrangement.chords,
        vocal_notes=vocal_raw,
        sec_for_time=sec_for_time,
        markers=marker_events,
    )

    all_pitches = [n.pitch for n in vocal_raw] or [68]
    p_min, p_max = min(all_pitches), max(all_pitches)
    p_span = max(4.0, float(p_max - p_min))

    def phrase_for(t: float) -> VocalPhrase | None:
        for ph in phrase_list:
            if ph.start - 0.05 <= t <= ph.end + 0.05:
                return ph
        return None

    # Precompute accompaniment onset times as a NumPy array once for selective melody lead.
    accomp_onsets_arr = np.asarray(
        sorted(
            [n.start for n in arrangement.lh_notes]
            + [n.start for n in arrangement.rh_notes if n.voice != "vocal_lead"]
        ),
        dtype=np.float64,
    )

    def has_simultaneous_accomp(t: float, tol: float = 0.038) -> bool:
        if accomp_onsets_arr.size == 0:
            return False
        idx = int(np.searchsorted(accomp_onsets_arr, t))
        if idx < accomp_onsets_arr.size and abs(float(accomp_onsets_arr[idx]) - t) <= tol:
            return True
        return idx > 0 and abs(float(accomp_onsets_arr[idx - 1]) - t) <= tol

    # 1. Express vocal lead: blend real dry_lead RMS velocity, falsetto sensitivity, selective lead.
    vocal_keys = {(int(round(n.start * 1000)), n.pitch) for n in vocal_raw}
    rng = np.random.default_rng(20261217)
    rh_harmony_pool: list[NoteEvent] = []
    vocal_pool: list[NoteEvent] = []
    for n in arrangement.rh_notes:
        is_vocal = n.voice == "vocal_lead" or (
            n.voice is None and (int(round(n.start * 1000)), n.pitch) in vocal_keys
        )
        if is_vocal:
            vocal_pool.append(n)
        else:
            rh_harmony_pool.append(n)
    vocal_pool.sort(key=lambda n: (n.start, n.pitch))

    v_drift_vel = _ar1_sequence(len(vocal_pool), rng, rho=0.65, std=2.2)
    v_drift_t = _ar1_sequence(len(vocal_pool), rng, rho=0.65, std=0.004)
    expressed_vocal: list[NoteEvent] = []
    melody_leads_applied = 0

    for idx, n in enumerate(vocal_pool):
        dyn_label, _rub, _ped, _emo, _uc = sec_for_time(n.start)
        base_c = _dynamic_center(dyn_label)
        ph = phrase_for(n.start)
        arch = 0.0
        is_phrase_end = False
        if ph is not None:
            dur = max(0.2, ph.end - ph.start)
            pk_t = (
                ph.peak_time
                if (ph.peak_time is not None and ph.start <= ph.peak_time <= ph.end)
                else (ph.start + 0.65 * dur)
            )
            u_pk = max(0.25, min(0.88, (pk_t - ph.start) / dur))
            u = max(0.0, min(1.0, (n.start - ph.start) / dur))
            if u <= u_pk:
                arch = 18.0 * math.sin(0.5 * math.pi * (u / max(0.05, u_pk))) - 7.0
            else:
                arch = 18.0 * math.cos(0.5 * math.pi * ((u - u_pk) / max(0.05, 1.0 - u_pk))) - 9.0
            is_phrase_end = abs(n.end - ph.end) <= 0.14

        # Airy falsetto sensitivity: high pitch with soft original RMS stays tender/dolce.
        is_soft_falsetto = n.pitch >= p_max - 3 and n.velocity < 82
        pitch_lift = -6.0 if is_soft_falsetto else 8.0 * ((n.pitch - p_min) / p_span - 0.45)

        pos_in_bar = (n.start % bar_sec) / max(1e-4, beat_sec)
        metric = 4.5 if pos_in_bar < 0.16 else (1.8 if abs(pos_in_bar - 2.0) < 0.16 else -2.0)

        # Blend original dry_lead RMS velocity (50%) + section phrase arch (35%) + accent (15%).
        target_arch = base_c + arch + pitch_lift
        vel_f = (
            0.50 * float(n.velocity)
            + 0.35 * target_arch
            + 0.15 * (base_c + metric)
            + dyn_marker_vel_offset(n.start)
            + v_drift_vel[idx]
        )
        # Respect soft pp/p sections while allowing soaring f/ff peaks.
        vel = int(round(max(44.0, min(120.0, vel_f))))

        st_w = tmap(n.start) + float(np.clip(v_drift_t[idx], -0.008, 0.008))
        en_w = max(st_w + 0.06, tmap(n.end))

        # Duration-contrast articulation (legato stepwise overlap vs crisp repeat vs breath trim).
        if is_phrase_end:
            en_w = max(st_w + 0.07, st_w + 0.86 * (en_w - st_w))
        elif idx + 1 < len(vocal_pool):
            nxt = vocal_pool[idx + 1]
            gap = nxt.start - n.end
            if nxt.pitch == n.pitch and gap < 0.12:
                en_w = max(st_w + 0.05, en_w - 0.026)
            elif 0 < abs(nxt.pitch - n.pitch) <= 2 and gap <= 0.08:
                en_w = max(en_w, tmap(nxt.start) + 0.018)

        # Selective melody lead: advance 16–24 ms ONLY on simultaneous accomp attacks.
        lead_shift = 0.0
        if has_simultaneous_accomp(n.start):
            lead_shift = 0.022 if dyn_label.lower() in ("mf", "f", "ff") else 0.015
            melody_leads_applied += 1

        st_final = max(0.0, st_w - lead_shift)
        en_final = max(st_final + 0.06, en_w - lead_shift * 0.5)
        expressed_vocal.append(
            n.model_copy(
                update={
                    "start": st_final,
                    "end": en_final,
                    "velocity": vel,
                    "hand": "RH",
                    "voice": "vocal_lead",
                }
            )
        )

    # 2. Express RH inner harmony & fills (section-scaled dynamics, cohesive strikes).
    expressed_rh: list[NoteEvent] = list(expressed_vocal)
    rh_clusters = group_onset_clusters(rh_harmony_pool, tolerance_sec=0.032)
    rh_drift = _ar1_sequence(len(rh_clusters), rng, rho=0.60, std=1.8)
    for c_idx, cl in enumerate(rh_clusters):
        ordered = sorted(cl, key=lambda x: x.pitch)
        span = ordered[-1].pitch - ordered[0].pitch if len(ordered) >= 2 else 0
        roll_step = (0.020 / max(1, len(ordered) - 1)) if span >= 10 else 0.0
        for i, n in enumerate(ordered):
            dyn_label, _r, _p, _e, _u = sec_for_time(n.start)
            d_shift = {"ppp": -10, "pp": -7, "p": -4, "mp": 0, "mf": 2, "f": 5, "ff": 8}.get(
                dyn_label.lower(), 0
            )
            st_w = tmap(n.start) + i * roll_step
            en_w = max(st_w + 0.05, tmap(n.end))
            vel = int(
                round(
                    max(
                        28.0,
                        min(
                            74.0,
                            n.velocity
                            + d_shift
                            + 0.6 * dyn_marker_vel_offset(n.start)
                            + rh_drift[c_idx],
                        ),
                    )
                )
            )
            expressed_rh.append(n.model_copy(update={"start": st_w, "end": en_w, "velocity": vel}))

    # 3. Express LH accompaniment with SELECTIVE chord rolling (wide spans / cadences / peaks).
    expressed_lh: list[NoteEvent] = []
    lh_clusters = group_onset_clusters(arrangement.lh_notes, tolerance_sec=0.032)
    lh_drift = _ar1_sequence(len(lh_clusters), rng, rho=0.65, std=2.0)
    lh_rolls = 0
    chord_starts = [c.start for c in arrangement.chords]
    for c_idx, cl in enumerate(lh_clusters):
        ordered = sorted(cl, key=lambda x: x.pitch)
        span = ordered[-1].pitch - ordered[0].pitch if len(ordered) >= 2 else 0
        t0 = ordered[0].start
        ph = phrase_for(t0)
        at_chord_change = any(abs(t0 - cs) < 0.05 for cs in chord_starts)
        near_peak = ph is not None and ph.peak_time is not None and abs(t0 - ph.peak_time) < 0.35
        should_roll = len(ordered) >= 2 and (
            span >= 10 or (len(ordered) >= 3 and (at_chord_change or near_peak))
        )
        if should_roll:
            roll_total = 0.042 if span >= 10 else 0.026
            step = roll_total / max(1, len(ordered) - 1)
            lh_rolls += 1
        else:
            step = 0.0
        for i, n in enumerate(ordered):
            st_w = tmap(n.start) + i * step
            en_w = max(st_w + 0.05, tmap(n.end))
            dyn_label, _r, _p, _e, _u = sec_for_time(n.start)
            d_shift = {"ppp": -10, "pp": -7, "p": -4, "mp": 0, "mf": 3, "f": 6, "ff": 9}.get(
                dyn_label.lower(), 0
            )
            bass_boost = 4 if (i == 0 and n.pitch < 48) else 0
            vel = int(
                round(
                    max(
                        28.0,
                        min(
                            78.0,
                            n.velocity
                            + d_shift
                            + bass_boost
                            + 0.6 * dyn_marker_vel_offset(n.start)
                            + lh_drift[c_idx],
                        ),
                    )
                )
            )
            expressed_lh.append(
                n.model_copy(update={"start": st_w, "end": en_w, "velocity": vel, "hand": "LH"})
            )

    # 4. Post-expression vocal standout gate: enforce vel_margin >= 20 on overlapping accomp.
    v_only = [n for n in expressed_rh if n.voice == "vocal_lead"]

    def _duck_to_vocal(items: list[NoteEvent]) -> list[NoteEvent]:
        out: list[NoteEvent] = []
        for n in items:
            if n.voice == "vocal_lead":
                out.append(n)
                continue
            ov = [v.velocity for v in v_only if v.end > n.start - 0.02 and v.start < n.end + 0.02]
            if ov:
                cap = max(26, min(ov) - 20)
                if n.velocity > cap:
                    n = n.model_copy(update={"velocity": cap})
            out.append(n)
        return out

    expressed_rh = _duck_to_vocal(expressed_rh)
    expressed_lh = _duck_to_vocal(expressed_lh)
    # Re-enforce hand span (preserving vocal_lead) and zero same-pitch overlaps after timing shifts.
    for _pass in range(3):
        expressed_rh = _ensure_no_same_pitch_overlap(
            _clamp_rh_span_keeping_vocal(expressed_rh, max_span=12), min_gap_sec=0.025
        )
        expressed_lh = _ensure_no_same_pitch_overlap(
            enforce_hand_span(expressed_lh, max_span=12, keep_top=False), min_gap_sec=0.025
        )
        rh_ok = all(
            max(n.pitch for n in c) - min(n.pitch for n in c) <= 12
            for c in group_onset_clusters(expressed_rh)
        )
        lh_ok = all(
            max(n.pitch for n in c) - min(n.pitch for n in c) <= 12
            for c in group_onset_clusters(expressed_lh)
        )
        if rh_ok and lh_ok:
            break

    # 5. True syncopated (legato) CC64 pedaling + flutter dips + mandatory caesura clears + CC67.
    warped_chords = [
        c.model_copy(update={"start": tmap(c.start), "end": max(tmap(c.start) + 0.14, tmap(c.end))})
        for c in arrangement.chords
    ]
    warped_caesuras = [(tmap(tc), ps) for tc, ps in tmap.caesuras]
    pedals: list[PedalEvent] = []
    flutter_count = 0

    for c_idx, c in enumerate(warped_chords):
        dur = c.end - c.start
        if dur <= 0.18:
            continue
        _dyn, _r, sec_ped, _e, _u = sec_for_time(arrangement.chords[c_idx].start)
        v_inside = [
            v for v in expressed_rh if v.voice == "vocal_lead" and c.start <= v.start < c.end
        ]
        nps = len(v_inside) / max(0.2, dur)
        depth = (
            int(round(min(84, max(62, sec_ped * 0.74))))
            if nps >= 2.2
            else int(round(max(92, min(122, sec_ped))))
        )
        # Syncopated legato change: catch 35 ms after strike, hold RIGHT UP TO next chord strike!
        p_st = c.start + 0.035 if c_idx > 0 else c.start + 0.015
        p_en = c.end - 0.004 if c_idx + 1 < len(warped_chords) else c.end - 0.04
        if p_en <= p_st + 0.08:
            continue

        # Mandatory full CC64=0 breath clear across every caesura overlapping this chord.
        cuts = [(tc, ps) for tc, ps in warped_caesuras if p_st + 0.08 < tc < p_en - 0.08]
        if cuts:
            cur_st = p_st
            for tc, ps in cuts:
                seg_en = max(cur_st + 0.06, tc - 0.04)
                if seg_en > cur_st + 0.06:
                    pedals.append(PedalEvent(start=cur_st, end=seg_en, value=depth))
                # Keep damper fully cleared across the entire caesura pause `ps`.
                cur_st = tc + ps + 0.02
            if p_en - cur_st > 0.16:
                pedals.append(PedalEvent(start=cur_st, end=p_en, value=depth))
            continue

        # Subtle flutter/half-pedal dip mid-chord on dense chromatic/busy sustained bars.
        has_chromatic = any(
            (v.pitch - c.root_pc) % 12 in (1, 6, 10, 11) and p_st + 0.25 < v.start < p_en - 0.25
            for v in v_inside
        )
        if dur >= 2.4 and has_chromatic:
            mid = p_st + 0.52 * (p_en - p_st)
            pedals.append(PedalEvent(start=p_st, end=mid, value=depth))
            pedals.append(PedalEvent(start=mid + 0.002, end=mid + 0.09, value=max(42, depth // 2)))
            pedals.append(
                PedalEvent(start=mid + 0.092, end=p_en, value=max(64, int(round(depth * 0.90))))
            )
            flutter_count += 1
        else:
            pedals.append(PedalEvent(start=p_st, end=p_en, value=depth))

    # CC67 una corda soft pedal across intimate/pp/p sections.
    soft_pedals: list[PedalEvent] = []
    for c_idx, c in enumerate(warped_chords):
        dyn_label, _r, _p, _e, uc_flag = sec_for_time(arrangement.chords[c_idx].start)
        if uc_flag or dyn_label.lower() in ("ppp", "pp", "p"):
            if soft_pedals and c.start <= soft_pedals[-1].end + 0.05:
                prev = soft_pedals[-1]
                soft_pedals[-1] = prev.model_copy(update={"end": c.end})
            else:
                soft_pedals.append(PedalEvent(start=c.start, end=c.end, value=110))

    # Metrics.
    v_out = [n for n in expressed_rh if n.voice == "vocal_lead"]
    v_vels = [n.velocity for n in v_out] or [90]
    leads_ms: list[float] = []
    for vn in v_out:
        near_lh = [ln.start for ln in expressed_lh if abs(ln.start - vn.start) <= 0.075]
        if near_lh:
            leads_ms.append((vn.start - min(near_lh, key=lambda t: abs(t - vn.start))) * 1000.0)
    n_bars = max(
        2,
        int(
            math.ceil(
                max((n.end for n in (*expressed_rh, *expressed_lh)), default=bar_sec) / bar_sec
            )
        ),
    )
    bar_durs_ms = [(tmap((b + 1) * bar_sec) - tmap(b * bar_sec)) * 1000.0 for b in range(n_bars)]

    # Verify strict monotonicity on phrase timeline grid.
    sample_ts = np.linspace(0.0, total_end, 200)
    mapped_ts = np.array([tmap(float(x)) for x in sample_ts])
    monotonic_ok = bool(np.all(np.diff(mapped_ts) > 0.0))

    expr_arr = PianoArrangement(
        metadata=arrangement.metadata,
        tempo_bpm=arrangement.tempo_bpm,
        time_signature=arrangement.time_signature,
        key_signature=arrangement.key_signature,
        rh_notes=expressed_rh,
        lh_notes=expressed_lh,
        chords=warped_chords,
        pedal_events=pedals,
        soft_pedal_events=soft_pedals,
    )
    stats: dict[str, object] = {
        "vocal_vel_std": round(float(np.std(v_vels)), 2),
        "vocal_vel_min": int(min(v_vels)),
        "vocal_vel_max": int(max(v_vels)),
        "median_melody_lead_ms": round(float(np.median(leads_ms)), 1) if leads_ms else 0.0,
        "melody_leads_applied": melody_leads_applied,
        "selective_lh_rolls": lh_rolls,
        "caesura_count": len(tmap.caesuras),
        "total_breath_pause_ms": round(sum(ps for _t, ps in tmap.caesuras) * 1000.0, 1),
        "bar_dur_std_ms": round(float(np.std(bar_durs_ms)), 1) if len(bar_durs_ms) > 1 else 0.0,
        "monotonic_timeline": monotonic_ok,
        "pedal_events": len(pedals),
        "flutter_pedals": flutter_count,
        "soft_pedal_events": len(soft_pedals),
    }
    return expr_arr, stats
