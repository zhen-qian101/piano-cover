"""Melody-aware locked-vocal piano composer with hard vocal-standout invariants."""

from __future__ import annotations

import math

from piano_cover.arrange.hands import enforce_hand_span, group_onset_clusters
from piano_cover.arrange.textures import (
    DYNAMIC_BASE_VEL,
    EXTENDED_CHORD_INTERVALS,
    render_texture_segment,
    select_phrase_textures,
)
from piano_cover.models import (
    ArrangementBlueprint,
    ArrangementStyle,
    ChordEvent,
    Difficulty,
    NoteEvent,
    PedalEvent,
    PianoArrangement,
    SectionPlan,
    VocalLeadSheet,
    VocalPhrase,
    clamp_piano_pitch,
)


def _beats_per_bar(time_signature: str) -> int:
    try:
        return max(2, min(12, int(time_signature.split("/")[0])))
    except Exception:
        return 4


def _bar_beat_to_sec(
    bar: int, beat: float, beat_times: list[float], beat_sec: float, bpb: int
) -> float:
    idx_f = bar * bpb + beat
    if len(beat_times) >= 2:
        idx = int(math.floor(idx_f))
        frac = idx_f - idx
        if 0 <= idx < len(beat_times) - 1:
            return float(beat_times[idx] + frac * (beat_times[idx + 1] - beat_times[idx]))
        if idx >= len(beat_times) - 1:
            tail_step = float(beat_times[-1] - beat_times[-2])
            return float(beat_times[-1] + (idx_f - (len(beat_times) - 1)) * tail_step)
    return max(0.0, idx_f * beat_sec)


def detect_vocal_phrases(
    vocal_notes: list[NoteEvent],
    tempo_bpm: float,
    time_signature: str = "4/4",
    min_rest_sec: float = 0.55,
    beat_times: list[float] | None = None,
) -> list[VocalPhrase]:
    """Group vocal notes into phrases separated by breath rests with peak_time and breath_gap."""
    if not vocal_notes:
        return []
    beat_sec = 60.0 / max(20.0, tempo_bpm)
    bpb = _beats_per_bar(time_signature)
    bar_sec = beat_sec * bpb
    ordered = sorted(vocal_notes, key=lambda n: (n.start, n.pitch))

    def _bar_of(t: float) -> int:
        if beat_times and len(beat_times) >= 2:
            for i in range(len(beat_times) - 1):
                if beat_times[i] <= t < beat_times[i + 1]:
                    return i // bpb
            if t >= beat_times[-1]:
                return (len(beat_times) - 1) // bpb
        return int(max(0.0, t) / max(0.2, bar_sec))

    groups: list[list[NoteEvent]] = []
    cur = [ordered[0]]
    for n in ordered[1:]:
        if n.start - cur[-1].end >= min_rest_sec:
            groups.append(cur)
            cur = [n]
        else:
            cur.append(n)
    groups.append(cur)

    phrases: list[VocalPhrase] = []
    for idx, grp in enumerate(groups):
        st, en = grp[0].start, max(x.end for x in grp)
        # Actual musical climax: prefer weighted pitch + velocity peak inside the phrase.
        peak_note = max(grp, key=lambda x: (x.pitch * 1.1 + x.velocity * 0.15, x.start))
        gap_next = (groups[idx + 1][0].start - en) if idx + 1 < len(groups) else 0.0
        phrases.append(
            VocalPhrase(
                start=st,
                end=en,
                bar_start=_bar_of(st),
                bar_end=_bar_of(en),
                peak_pitch=max(x.pitch for x in grp),
                peak_time=peak_note.start,
                breath_gap_sec=max(0.0, float(gap_next)),
            )
        )
    return phrases


def _apply_reharmonizations(
    base_chords: list[ChordEvent],
    blueprint: ArrangementBlueprint | None,
    beat_times: list[float],
    beat_sec: float,
    bpb: int,
    total_end: float,
) -> list[ChordEvent]:
    if not blueprint or not blueprint.reharmonizations:
        return list(base_chords)
    reharms = sorted(blueprint.reharmonizations, key=lambda c: (c.bar, c.beat))
    reharm_events: list[ChordEvent] = []
    for idx, rc in enumerate(reharms):
        st = _bar_beat_to_sec(rc.bar, rc.beat, beat_times, beat_sec, bpb)
        en = (
            _bar_beat_to_sec(reharms[idx + 1].bar, reharms[idx + 1].beat, beat_times, beat_sec, bpb)
            if idx + 1 < len(reharms)
            else max(st + bpb * beat_sec, total_end)
        )
        if en > st + 0.08:
            reharm_events.append(
                ChordEvent(
                    start=st,
                    end=en,
                    root_pc=rc.root_pc,
                    quality=rc.quality,
                    symbol=rc.symbol,
                    bass_pc=rc.bass_pc,
                )
            )
    if not reharm_events:
        return list(base_chords)

    # Keep base chords outside reharmonized windows so partial reharms blend seamlessly.
    out: list[ChordEvent] = list(reharm_events)
    for bc in base_chords:
        overlaps = any(
            rc.start < bc.end - 0.05 and rc.end > bc.start + 0.05 for rc in reharm_events
        )
        if not overlaps:
            out.append(bc)
    return sorted(out, key=lambda c: c.start)


def _chord_at(chords: list[ChordEvent], t: float) -> ChordEvent | None:
    for c in chords:
        if c.start - 0.01 <= t < c.end + 0.01:
            return c
    if chords:
        return min(chords, key=lambda c: abs(c.start - t))
    return None


def _active_vocal_pitch_floor(
    vocal_notes: list[NoteEvent], st: float, en: float, pad: float = 0.025
) -> int | None:
    hits = [v.pitch for v in vocal_notes if v.end > st - pad and v.start < en + pad]
    return min(hits) if hits else None


def _dedupe_same_pitch_overlaps(
    notes: list[NoteEvent], min_gap_sec: float = 0.025
) -> list[NoteEvent]:
    """Eliminate same-pitch overlaps while keeping immutable vocal_lead onsets intact."""
    if not notes:
        return []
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
                if prev.voice == "vocal_lead" and cur.voice != "vocal_lead":
                    # Preserve locked vocal note: drop conflicting accomp note if it starts inside vocal.
                    if cur.start < prev.end + min_gap_sec:
                        continue
                else:
                    trimmed_end = max(prev.start + 0.03, cur.start - min_gap_sec)
                    if trimmed_end <= prev.start + 0.035 and prev.voice != "vocal_lead":
                        out[prev_idx] = prev.model_copy(update={"end": prev.start + 0.035})
                    else:
                        out[prev_idx] = prev.model_copy(update={"end": trimmed_end})
                    if cur.voice != "vocal_lead" and cur.start < out[prev_idx].end + min_gap_sec:
                        continue
        last_by_pitch[cur.pitch] = len(out)
        out.append(cur)
    return sorted(out, key=lambda n: (n.start, n.pitch))


def _clamp_rh_span_keeping_vocal(
    rh_notes: list[NoteEvent],
    max_span: int = 12,
    tolerance_sec: float = 0.03,
) -> list[NoteEvent]:
    """Enforce `max_span` on RH clusters to convergence while ALWAYS preserving `vocal_lead`."""
    if not rh_notes:
        return []
    current = sorted(rh_notes, key=lambda n: (n.start, n.pitch))
    for _pass in range(8):
        out: list[NoteEvent] = []
        for cluster in group_onset_clusters(current, tolerance_sec=tolerance_sec):
            vocals = [n for n in cluster if n.voice == "vocal_lead"]
            others = [n for n in cluster if n.voice != "vocal_lead"]
            if not others:
                out.extend(vocals)
                continue
            if vocals:
                top_v = max(n.pitch for n in vocals)
                kept = list(vocals)
                for o in sorted(others, key=lambda n: n.pitch, reverse=True):
                    if abs(top_v - o.pitch) <= max_span and min(
                        n.pitch for n in (*kept, o)
                    ) + max_span >= max(n.pitch for n in (*kept, o)):
                        kept.append(o)
                out.extend(kept)
            else:
                out.extend(
                    enforce_hand_span(
                        cluster, max_span=max_span, keep_top=True, tolerance_sec=tolerance_sec
                    )
                )
        nxt = sorted(out, key=lambda n: (n.start, n.pitch))
        all_ok = all(
            max(n.pitch for n in c) - min(n.pitch for n in c) <= max_span
            for c in group_onset_clusters(nxt, tolerance_sec=tolerance_sec)
        )
        if all_ok or [(n.start, n.pitch) for n in nxt] == [(n.start, n.pitch) for n in current]:
            return nxt
        current = nxt
    return current


def enforce_vocal_standout_invariants(
    vocal_notes: list[NoteEvent],
    rh_accomp: list[NoteEvent],
    lh_notes: list[NoteEvent],
    min_gap_semitones: int = 3,
    max_span: int = 12,
    vel_margin: int = 22,
) -> tuple[list[NoteEvent], list[NoteEvent], dict[str, object]]:
    """Hard gate: lock vocal_lead untouched, enforce <= vocal-3 st ceiling, span <= 12, 0 overlaps."""
    locked_vocal = [
        n.model_copy(update={"hand": "RH", "voice": "vocal_lead"})
        for n in sorted(vocal_notes, key=lambda x: (x.start, x.pitch))
    ]
    folded = 0
    dropped = 0
    trimmed = 0

    def filter_accomp(items: list[NoteEvent], hand: str) -> list[NoteEvent]:
        nonlocal folded, dropped, trimmed
        out: list[NoteEvent] = []
        for n in sorted(items, key=lambda x: (x.start, x.pitch)):
            pitch = clamp_piano_pitch(n.pitch)
            st, en = n.start, max(n.start + 0.05, n.end)
            # Clip fills (and any pitch-colliding accomp notes) cleanly before next vocal entrance.
            entering = [v for v in locked_vocal if st + 0.05 < v.start < en + 0.03]
            if (
                entering
                and _active_vocal_pitch_floor(locked_vocal, st, st + 0.04, pad=0.015) is None
            ):
                entering_floor = min(v.pitch for v in entering)
                if n.voice == "rh_fill" or pitch > entering_floor - min_gap_semitones:
                    en = max(st + 0.04, min(v.start for v in entering) - 0.14)
                    if en <= st + 0.05:
                        dropped += 1
                        continue
                    trimmed += 1

            v_floor = _active_vocal_pitch_floor(locked_vocal, st, en, pad=0.025)
            if v_floor is not None:
                ceiling = v_floor - min_gap_semitones
                if pitch > ceiling:
                    moved = pitch
                    while moved > ceiling:
                        moved -= 12
                    if moved < 28 or moved > ceiling:
                        dropped += 1
                        continue
                    pitch = moved
                    folded += 1
                # Cap accomp velocity strictly below overlapping vocal velocity.
                overlapping_vels = [
                    v.velocity for v in locked_vocal if v.end > st - 0.025 and v.start < en + 0.025
                ]
                max_acc_vel = max(32, min(overlapping_vels) - vel_margin)
                vel = min(n.velocity, max_acc_vel)
            else:
                vel = min(78, max(30, n.velocity))

            role = n.voice or ("rh_harmony" if hand == "RH" else "lh_accomp")
            out.append(
                n.model_copy(
                    update={
                        "pitch": clamp_piano_pitch(pitch),
                        "start": st,
                        "end": en,
                        "velocity": max(28, min(124, vel)),
                        "hand": "RH" if hand == "RH" else "LH",
                        "voice": role,
                    }
                )
            )
        return out

    clean_rh_acc = filter_accomp(rh_accomp, "RH")
    clean_lh = filter_accomp(lh_notes, "LH")

    # Enforce span limits (preserving locked vocal in RH and lowest bass in LH).
    rh_combined = _clamp_rh_span_keeping_vocal([*locked_vocal, *clean_rh_acc], max_span=max_span)
    lh_spanned = enforce_hand_span(clean_lh, max_span=max_span, keep_top=False)

    # Zero same-pitch overlaps globally per hand.
    rh_final = _dedupe_same_pitch_overlaps(rh_combined, min_gap_sec=0.025)
    lh_final = _dedupe_same_pitch_overlaps(lh_spanned, min_gap_sec=0.025)

    # Measure clearance across 10 ms active-vocal frames.
    all_acc = [*lh_final, *[n for n in rh_final if n.voice != "vocal_lead"]]
    clear_3st = 0
    total_f = 0
    if locked_vocal:
        t = min(v.start for v in locked_vocal)
        t_max = max(v.end for v in locked_vocal)
        while t <= t_max:
            av = [v.pitch for v in locked_vocal if v.start <= t < v.end]
            if av:
                total_f += 1
                v_low = min(av)
                if not any(
                    a.pitch > v_low - min_gap_semitones for a in all_acc if a.start <= t < a.end
                ):
                    clear_3st += 1
            t += 0.01

    rh_vocal_count = sum(1 for n in rh_final if n.voice == "vocal_lead")
    max_rh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(rh_final)),
        default=0,
    )
    max_lh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(lh_final)),
        default=0,
    )
    stats: dict[str, object] = {
        "locked_vocal_notes": len(locked_vocal),
        "emitted_vocal_notes": rh_vocal_count,
        "vocal_clearance_3st_pct": round(100.0 * clear_3st / max(1, total_f), 2),
        "folded_notes": folded,
        "dropped_notes": dropped,
        "trimmed_notes": trimmed,
        "max_rh_span": max_rh_span,
        "max_lh_span": max_lh_span,
    }
    return rh_final, lh_final, stats


def compose_vocal_piano_arrangement(
    lead_sheet: VocalLeadSheet,
    style: ArrangementStyle = ArrangementStyle.BALLAD,
    difficulty: Difficulty = Difficulty.ADVANCED,
    blueprint: ArrangementBlueprint | None = None,
) -> tuple[PianoArrangement, dict[str, object]]:
    """Compose a rich melody-aware piano cover around a locked `VocalLeadSheet`."""
    beat_sec = 60.0 / max(20.0, lead_sheet.tempo_bpm)
    bpb = _beats_per_bar(lead_sheet.time_signature)
    bar_sec = beat_sec * bpb

    vocal_notes = [
        n.model_copy(update={"hand": "RH", "voice": "vocal_lead"})
        for n in sorted(lead_sheet.vocal_notes, key=lambda x: (x.start, x.pitch))
    ]
    octave_shift_st = 0
    if vocal_notes:
        pitches_sorted = sorted(n.pitch for n in vocal_notes)
        median_pitch = pitches_sorted[len(pitches_sorted) // 2]
        p95_idx = min(len(pitches_sorted) - 1, int(0.95 * (len(pitches_sorted) - 1)))
        p95_pitch = pitches_sorted[p95_idx]
        if median_pitch < 64 and p95_pitch + 12 <= 96:
            octave_shift_st = 12
            vocal_notes = [
                n.model_copy(update={"pitch": clamp_piano_pitch(n.pitch + 12)}) for n in vocal_notes
            ]
    phrases = (
        [
            p.model_copy(update={"peak_pitch": clamp_piano_pitch(p.peak_pitch + octave_shift_st)})
            for p in lead_sheet.phrases
        ]
        if lead_sheet.phrases
        else detect_vocal_phrases(
            vocal_notes,
            lead_sheet.tempo_bpm,
            lead_sheet.time_signature,
            beat_times=lead_sheet.beat_times or None,
        )
    )

    total_end = max(
        [n.end for n in vocal_notes] + [c.end for c in lead_sheet.chords] + [bar_sec * 4]
    )
    total_bars = max(1, int(math.ceil(total_end / max(0.2, bar_sec))))

    chords = _apply_reharmonizations(
        lead_sheet.chords, blueprint, lead_sheet.beat_times, beat_sec, bpb, total_end
    )
    if not chords:
        chords = [ChordEvent(start=0.0, end=total_end, root_pc=0, quality="maj", symbol="C")]

    sections: list[SectionPlan] = (
        list(blueprint.sections)
        if blueprint and blueprint.sections
        else select_phrase_textures(phrases, total_bars, style)
    )

    def section_for_time(t: float) -> SectionPlan:
        bar_idx = int(max(0.0, t) / max(0.2, bar_sec))
        for sec in sections:
            if sec.start_bar <= bar_idx <= sec.end_bar:
                return sec
        return sections[-1]

    # 1. Realize melody-aware LH accompaniment with smooth voice leading.
    lh_notes: list[NoteEvent] = []
    prev_center: float | None = None
    for chord in chords:
        sec = section_for_time(chord.start)
        base_vel = DYNAMIC_BASE_VEL.get(sec.dynamic, 52)
        if difficulty == Difficulty.BEGINNER:
            base_vel = max(38, base_vel - 6)
            tex_use = "intimate_shell_pad"
        else:
            tex_use = sec.texture

        # Thin LH automatically during dense vocal phrasing (>= 2.8 notes/s inside this chord).
        chord_dur = max(0.2, chord.end - chord.start)
        active_v = [v for v in vocal_notes if chord.start <= v.start < chord.end]
        vocal_nps = len(active_v) / chord_dur
        dens_scale = sec.density * (
            0.62 if vocal_nps >= 2.8 else (0.85 if vocal_nps >= 1.9 else 1.08)
        )
        ceiling = (min(v.pitch for v in active_v) - 3) if active_v else 60
        ceiling = max(44, min(62, ceiling))

        seg_notes, prev_center = render_texture_segment(
            texture=tex_use,
            chord=chord,
            start=chord.start,
            end=chord.end,
            beat_sec=beat_sec,
            base_vel=base_vel,
            density_scale=dens_scale,
            prev_center_pitch=prev_center,
            upper_ceiling=ceiling,
        )
        lh_notes.extend(seg_notes)

    # 2. Tuck gentle RH inner harmony (3rds/6ths/chord tones) under sustained vocal notes.
    rh_accomp: list[NoteEvent] = []
    if difficulty != Difficulty.BEGINNER:
        for v in vocal_notes:
            sec = section_for_time(v.start)
            if not sec.rh_harmony or v.duration < beat_sec * 0.85:
                continue
            ch = _chord_at(chords, v.start)
            if not ch:
                continue
            intervals = EXTENDED_CHORD_INTERVALS.get(ch.quality, EXTENDED_CHORD_INTERVALS["maj"])
            chord_pcs = {(ch.root_pc + iv) % 12 for iv in intervals}
            # Choose warm chord tone strictly 3..9 semitones below vocal melody.
            candidates = [
                p for p in range(max(36, v.pitch - 9), v.pitch - 2) if (p % 12) in chord_pcs
            ]
            if not candidates:
                continue
            harm_pitch = max(candidates)
            harm_vel = max(34, min(64, v.velocity - 28))
            rh_accomp.append(
                NoteEvent(
                    pitch=clamp_piano_pitch(harm_pitch),
                    start=v.start,
                    end=max(v.start + 0.12, v.end - 0.04),
                    velocity=harm_vel,
                    hand="RH",
                    voice="rh_harmony",
                )
            )

    # 3. Sparkling harp turnaround fills inside vocal breath rests (>= 0.92 s), unless suppressed.
    rest_fills = 0
    for idx in range(len(vocal_notes) - 1):
        gap_st = vocal_notes[idx].end + 0.08
        gap_en = vocal_notes[idx + 1].start - 0.15
        if gap_en - gap_st < 0.92:
            continue
        sec_gap = section_for_time(gap_st)
        if sec_gap.suppress_rest_fills:
            continue
        ch = _chord_at(chords, gap_st)
        if not ch:
            continue
        intervals = EXTENDED_CHORD_INTERVALS.get(ch.quality, EXTENDED_CHORD_INTERVALS["maj"])
        pcs = sorted({(ch.root_pc + iv) % 12 for iv in intervals})
        anchor = max(48, min(67, vocal_notes[idx].pitch - 5))
        arp_pitches = sorted(
            {p for p in range(anchor - 4, anchor + 14) if (p % 12) in pcs and 44 <= p <= 79}
        )
        if len(arp_pitches) < 3:
            continue
        n_fill = min(5, max(3, int((gap_en - gap_st) / 0.19)))
        chosen = arp_pitches[:n_fill]
        step = min(0.24, (gap_en - gap_st) / float(n_fill + 0.6))
        for k, fp in enumerate(chosen):
            fst = gap_st + k * step
            fen = min(gap_en, fst + max(0.22, step * 2.1))
            if fen > fst + 0.06:
                fill_ev = NoteEvent(
                    pitch=clamp_piano_pitch(fp),
                    start=fst,
                    end=fen,
                    velocity=max(36, min(60, 44 + k * 3)),
                    hand="RH" if fp >= 58 else "LH",
                    voice="rh_fill",
                )
                if fp >= 58:
                    rh_accomp.append(fill_ev)
                else:
                    lh_notes.append(fill_ev)
                rest_fills += 1

    # 4. Inject beat-indexed bespoke notes from blueprint (Gemini 4 Neon intros/fills/counter-melodies).
    bespoke_added = 0
    if blueprint and blueprint.bespoke_notes:
        for bn in blueprint.bespoke_notes:
            st = _bar_beat_to_sec(bn.bar, bn.beat, lead_sheet.beat_times, beat_sec, bpb)
            en = max(st + 0.08, st + bn.dur_beats * beat_sec)
            ev = NoteEvent(
                pitch=clamp_piano_pitch(bn.pitch),
                start=st,
                end=en,
                velocity=max(30, min(86 if bn.voice == "rh_fill" else 78, bn.velocity)),
                hand=bn.hand,
                voice=bn.voice,
            )
            if bn.hand == "RH":
                rh_accomp.append(ev)
            else:
                lh_notes.append(ev)
            bespoke_added += 1

    # 5. Enforce non-negotiable vocal-standout & playability invariants.
    rh_final, lh_final, gate_stats = enforce_vocal_standout_invariants(
        vocal_notes=vocal_notes,
        rh_accomp=rh_accomp,
        lh_notes=lh_notes,
        min_gap_semitones=3,
        max_span=12,
        vel_margin=22,
    )

    pedals = [
        PedalEvent(
            start=c.start + 0.015,
            end=max(c.start + 0.14, c.end - 0.045),
            value=section_for_time(c.start).pedal_depth,
        )
        for c in chords
        if c.end - c.start > 0.18
    ]

    arr = PianoArrangement(
        metadata=lead_sheet.metadata,
        tempo_bpm=lead_sheet.tempo_bpm,
        time_signature=lead_sheet.time_signature,
        key_signature=lead_sheet.key_signature,
        rh_notes=rh_final,
        lh_notes=lh_final,
        chords=chords,
        pedal_events=pedals,
    )
    stats: dict[str, object] = {
        **gate_stats,
        "octave_shift_st": octave_shift_st,
        "sections": len(sections),
        "rest_fill_notes": rest_fills,
        "bespoke_notes_added": bespoke_added,
        "rh_notes": len(rh_final),
        "lh_notes": len(lh_final),
        "total_notes": len(rh_final) + len(lh_final),
    }
    return arr, stats
