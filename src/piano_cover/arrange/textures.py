"""Curated 12-texture real-pianist accompaniment bank with smooth voice leading."""

from __future__ import annotations

from piano_cover.models import (
    ArrangementStyle,
    ChordEvent,
    NoteEvent,
    SectionPlan,
    VocalPhrase,
    clamp_piano_pitch,
)

EXTENDED_CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "maj7": (0, 4, 7, 11),
    "maj9": (0, 4, 7, 11, 14),
    "add9": (0, 4, 7, 14),
    "6": (0, 4, 7, 9),
    "69": (0, 4, 7, 9, 14),
    "m7": (0, 3, 7, 10),
    "m9": (0, 3, 7, 10, 14),
    "m11": (0, 3, 7, 10, 14, 17),
    "madd9": (0, 3, 7, 14),
    "m7b5": (0, 3, 6, 10),
    "7": (0, 4, 7, 10),
    "9": (0, 4, 7, 10, 14),
    "7sus4": (0, 5, 7, 10),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
}

TEXTURE_NAMES: tuple[str, ...] = (
    "intimate_shell_pad",
    "warm_broken_triad",
    "ballad_1_5_8_10_arp",
    "rnb_jazz_shell_9th",
    "neo_soul_syncopated_walk",
    "prechorus_rising_pulse",
    "lush_sweeping_16th",
    "chorus_octave_bass_wave",
    "virtuoso_wide_arp",
    "bridge_sparse_bells",
    "tacet_breath",
    "dissolving_coda",
)

DYNAMIC_BASE_VEL: dict[str, int] = {
    "pp": 40,
    "p": 46,
    "mp": 52,
    "mf": 58,
    "f": 64,
    "ff": 69,
}


def build_voice_led_voicing(
    chord: ChordEvent,
    prev_center_pitch: float | None = None,
    low_register: int = 36,
    upper_ceiling: int = 60,
) -> dict[str, int | list[int]]:
    """Return bass root + smoothly voice-led inner chord tones inside piano range."""
    bass_pc = (chord.bass_pc if chord.bass_pc is not None else chord.root_pc) % 12
    bass = low_register + bass_pc
    while bass > low_register + 11:
        bass -= 12
    while bass < 28:
        bass += 12
    bass = clamp_piano_pitch(bass)

    intervals = EXTENDED_CHORD_INTERVALS.get(chord.quality, EXTENDED_CHORD_INTERVALS["maj"])
    raw_pcs = [(chord.root_pc + iv) % 12 for iv in intervals]
    target = prev_center_pitch if prev_center_pitch is not None else 50.0

    # Place chord tones smoothly closest to previous voicing center, strictly below upper_ceiling.
    upper_tones: list[int] = []
    for iv in intervals:
        pc = (chord.root_pc + iv) % 12
        candidates = [pc + 12 * oct_i for oct_i in range(2, 6)]
        valid = [p for p in candidates if max(bass + 5, 38) <= p <= upper_ceiling]
        if not valid:
            valid = [clamp_piano_pitch(48 + pc)]
        best = min(valid, key=lambda p: abs(p - target))
        if best not in upper_tones:
            upper_tones.append(best)
    upper_tones.sort()

    fifth_iv = 7
    if 6 in intervals:
        fifth_iv = 6
    elif 8 in intervals:
        fifth_iv = 8
    fifth = bass + fifth_iv
    if fifth > upper_ceiling:
        fifth -= 12
    fifth = clamp_piano_pitch(fifth)

    third_iv = intervals[1] if len(intervals) > 1 else 4
    tenth = bass + 12 + third_iv
    while tenth > upper_ceiling and tenth - 12 >= bass + 3:
        tenth -= 12
    tenth = clamp_piano_pitch(tenth)

    octave = clamp_piano_pitch(bass + 12 if bass + 12 <= upper_ceiling else bass)
    ninth = clamp_piano_pitch(
        next(
            (p for p in upper_tones if (p % 12) == ((chord.root_pc + 2) % 12)),
            upper_tones[-1] if upper_tones else octave,
        )
    )
    seventh = clamp_piano_pitch(
        next(
            (p for p in upper_tones if (p % 12) == ((chord.root_pc + intervals[-1]) % 12)),
            octave,
        )
    )
    if not upper_tones:
        upper_tones = [fifth, octave]

    return {
        "bass": bass,
        "low_octave": clamp_piano_pitch(bass - 12 if bass - 12 >= 24 else bass),
        "fifth": fifth,
        "octave": octave,
        "tenth": tenth,
        "ninth": ninth,
        "seventh": seventh,
        "upper": upper_tones,
        "pcs": raw_pcs,
    }


def _emit_step_notes(
    start: float,
    end: float,
    step_sec: float,
    seq: list[int],
    hold_ratio: float,
    base_vel: int,
    hand: str = "LH",
    voice: str = "lh_accomp",
) -> list[NoteEvent]:
    notes: list[NoteEvent] = []
    if step_sec <= 0.04 or end <= start + 0.03 or not seq:
        return notes
    t = start
    idx = 0
    while t < end - 0.04:
        p = clamp_piano_pitch(seq[idx % len(seq)])
        dur = min(step_sec * hold_ratio, max(0.06, end - t))
        accent = 5 if idx % len(seq) == 0 else (-3 if idx % 2 == 1 else 0)
        vel = max(32, min(78, base_vel + accent))
        notes.append(
            NoteEvent(
                pitch=p,
                start=t,
                end=max(t + 0.05, t + dur),
                velocity=vel,
                hand="RH" if hand == "RH" else "LH",
                voice=voice,  # type: ignore[arg-type]
            )
        )
        t += step_sec
        idx += 1
    return notes


def render_texture_segment(
    texture: str,
    chord: ChordEvent,
    start: float,
    end: float,
    beat_sec: float,
    base_vel: int = 52,
    density_scale: float = 1.0,
    prev_center_pitch: float | None = None,
    upper_ceiling: int = 60,
) -> tuple[list[NoteEvent], float]:
    """Realize one accompaniment texture over `[start, end]`, returning `(notes, next_center)`."""
    if end <= start + 0.08 or texture == "tacet_breath":
        return [], prev_center_pitch if prev_center_pitch is not None else 48.0

    tex = texture if texture in TEXTURE_NAMES else "ballad_1_5_8_10_arp"
    v = build_voice_led_voicing(
        chord,
        prev_center_pitch=prev_center_pitch,
        low_register=36,
        upper_ceiling=max(46, upper_ceiling),
    )
    bass = int(v["bass"])
    low_oct = int(v["low_octave"])
    fifth = int(v["fifth"])
    octave = int(v["octave"])
    tenth = int(v["tenth"])
    ninth = int(v["ninth"])
    seventh = int(v["seventh"])
    upper = list(v["upper"])  # type: ignore[arg-type]
    next_center = float(sum(upper) / max(1, len(upper)))

    # Thin rhythmic subdivision when melody is busy (density_scale < 0.72).
    sub_factor = 1.0 if density_scale >= 0.72 else 2.0
    notes: list[NoteEvent] = []

    if tex == "intimate_shell_pad":
        dur = max(0.15, end - start - 0.04)
        notes.append(
            NoteEvent(
                pitch=bass,
                start=start,
                end=start + dur,
                velocity=base_vel + 4,
                hand="LH",
                voice="lh_bass",
            )
        )
        for idx, p in enumerate(upper[:2]):
            if p != bass:
                notes.append(
                    NoteEvent(
                        pitch=p,
                        start=start + 0.02 * (idx + 1),
                        end=start + dur,
                        velocity=max(32, base_vel - 6 - idx * 2),
                        hand="LH",
                        voice="lh_accomp",
                    )
                )

    elif tex == "warm_broken_triad":
        seq = [bass, *upper[:3]]
        notes.extend(_emit_step_notes(start, end, beat_sec * 0.5 * sub_factor, seq, 1.45, base_vel))

    elif tex == "ballad_1_5_8_10_arp":
        seq = (
            [bass, fifth, octave, tenth]
            if density_scale < 1.15
            else [bass, fifth, octave, tenth, octave, fifth]
        )
        notes.extend(_emit_step_notes(start, end, beat_sec * 0.5 * sub_factor, seq, 1.55, base_vel))

    elif tex == "rnb_jazz_shell_9th":
        dur = max(0.15, end - start - 0.05)
        notes.append(
            NoteEvent(
                pitch=bass,
                start=start,
                end=start + dur,
                velocity=base_vel + 6,
                hand="LH",
                voice="lh_bass",
            )
        )
        shell = sorted({p for p in (seventh, ninth, tenth) if p != bass})
        # Warm neo-soul syncopated pulse on beats 1 and 2.5.
        for idx, p in enumerate(shell[:3]):
            notes.append(
                NoteEvent(
                    pitch=p,
                    start=start + 0.015 * (idx + 1),
                    end=min(end - 0.03, start + beat_sec * 1.45),
                    velocity=max(32, base_vel - 4),
                    hand="LH",
                    voice="lh_accomp",
                )
            )
        push_t = start + beat_sec * 2.5
        if push_t < end - 0.14 and density_scale >= 0.7:
            for p in shell[:2]:
                notes.append(
                    NoteEvent(
                        pitch=p,
                        start=push_t,
                        end=min(end - 0.03, push_t + beat_sec * 1.1),
                        velocity=max(32, base_vel - 8),
                        hand="LH",
                        voice="lh_accomp",
                    )
                )

    elif tex == "neo_soul_syncopated_walk":
        seq = [bass, seventh, ninth, tenth, octave, fifth]
        step = beat_sec * 0.5 * sub_factor
        t = start
        idx = 0
        while t < end - 0.05:
            swing = 0.04 * beat_sec if idx % 2 == 1 else 0.0
            on_t = min(end - 0.05, t + swing)
            p = seq[idx % len(seq)]
            role = "lh_bass" if idx == 0 else "lh_accomp"
            notes.append(
                NoteEvent(
                    pitch=p,
                    start=on_t,
                    end=min(end - 0.02, on_t + step * 1.25),
                    velocity=max(32, min(76, base_vel + (6 if idx == 0 else -4))),
                    hand="LH",
                    voice=role,
                )
            )
            t += step
            idx += 1

    elif tex == "prechorus_rising_pulse":
        t = start
        idx = 0
        step = beat_sec * 0.5 * sub_factor
        while t < end - 0.05:
            prog = (t - start) / max(0.1, end - start)
            v_cur = int(round(min(74, base_vel - 4 + prog * 12.0)))
            if idx % 2 == 0:
                notes.append(
                    NoteEvent(
                        pitch=bass,
                        start=t,
                        end=min(end - 0.02, t + step * 1.3),
                        velocity=min(76, v_cur + 4),
                        hand="LH",
                        voice="lh_bass",
                    )
                )
            else:
                for p in upper[:2]:
                    notes.append(
                        NoteEvent(
                            pitch=p,
                            start=t,
                            end=min(end - 0.02, t + step * 0.9),
                            velocity=max(32, v_cur - 4),
                            hand="LH",
                            voice="lh_accomp",
                        )
                    )
            t += step
            idx += 1

    elif tex == "lush_sweeping_16th":
        seq = [bass, fifth, octave, tenth, ninth, tenth, octave, fifth]
        step = beat_sec * 0.25 * sub_factor
        notes.extend(_emit_step_notes(start, end, step, seq, 1.35, base_vel))

    elif tex == "chorus_octave_bass_wave":
        # Anchor octave bass on downbeat + flowing 8th/16th wave above.
        notes.append(
            NoteEvent(
                pitch=bass,
                start=start,
                end=min(end - 0.02, start + beat_sec * 1.2),
                velocity=min(78, base_vel + 8),
                hand="LH",
                voice="lh_bass",
            )
        )
        if low_oct < bass and (bass - low_oct) <= 12:
            notes.append(
                NoteEvent(
                    pitch=low_oct,
                    start=start,
                    end=min(end - 0.02, start + beat_sec * 1.2),
                    velocity=min(76, base_vel + 4),
                    hand="LH",
                    voice="lh_bass",
                )
            )
        seq = [fifth, octave, tenth, ninth, octave, fifth]
        step = (
            beat_sec * 0.333 * sub_factor if density_scale >= 1.15 else beat_sec * 0.5 * sub_factor
        )
        wave_st = start + beat_sec * 0.5
        if wave_st < end - 0.06:
            notes.extend(_emit_step_notes(wave_st, end, step, seq, 1.45, max(36, base_vel - 2)))

    elif tex == "virtuoso_wide_arp":
        seq = [low_oct, bass, fifth, octave, tenth, ninth, octave, fifth]
        step = beat_sec * 0.25 * sub_factor
        notes.extend(_emit_step_notes(start, end, step, seq, 1.25, min(72, base_vel + 2)))

    elif tex == "bridge_sparse_bells":
        dur = max(0.2, end - start - 0.05)
        notes.append(
            NoteEvent(
                pitch=bass,
                start=start,
                end=start + dur,
                velocity=max(32, base_vel - 2),
                hand="LH",
                voice="lh_bass",
            )
        )
        bell_t = start + beat_sec
        if bell_t < end - 0.12:
            notes.append(
                NoteEvent(
                    pitch=ninth,
                    start=bell_t,
                    end=min(end - 0.03, bell_t + beat_sec * 2.0),
                    velocity=max(32, base_vel - 8),
                    hand="LH",
                    voice="lh_accomp",
                )
            )

    elif tex == "dissolving_coda":
        roll_seq = sorted({p for p in (bass, fifth, octave, ninth, tenth)})
        for idx, p in enumerate(roll_seq[:5]):
            st = start + idx * min(0.14, (end - start) / max(3, len(roll_seq) + 1))
            if st < end - 0.15:
                notes.append(
                    NoteEvent(
                        pitch=p,
                        start=st,
                        end=end,
                        velocity=max(30, base_vel - 4 - idx * 3),
                        hand="LH",
                        voice="lh_bass" if idx == 0 else "lh_accomp",
                    )
                )

    return notes, next_center


def select_phrase_textures(
    phrases: list[VocalPhrase],
    total_bars: int,
    style: ArrangementStyle,
) -> list[SectionPlan]:
    """Build a dramaturgical section plan from vocal phrase register/energy (DP arc-inspired)."""
    total_bars = max(1, total_bars)
    if total_bars <= 4:
        tex = "rnb_jazz_shell_9th" if style == ArrangementStyle.POP else "ballad_1_5_8_10_arp"
        return [
            SectionPlan(
                name="main",
                start_bar=0,
                end_bar=total_bars - 1,
                texture=tex,
                dynamic="mp",
                density=0.95,
                rubato_pct=0.022,
                pedal_depth=98,
                rh_harmony=True,
            )
        ]

    # Segment into ~4-bar phrases and score relative intensity from vocal peak pitch.
    chunk = 4 if total_bars >= 12 else max(2, total_bars // 3)
    bar_peaks: dict[int, int] = {}
    for ph in phrases:
        for b in range(ph.bar_start, ph.bar_end + 1):
            bar_peaks[b] = max(bar_peaks.get(b, 58), ph.peak_pitch)
    all_peaks = list(bar_peaks.values()) or [68]
    p_min, p_max = min(all_peaks), max(all_peaks)
    p_span = max(4, p_max - p_min)

    plans: list[SectionPlan] = []
    bar = 0
    while bar < total_bars:
        end_b = min(total_bars - 1, bar + chunk - 1)
        pos = bar / float(max(1, total_bars - 1))
        seg_peaks = [bar_peaks[b] for b in range(bar, end_b + 1) if b in bar_peaks]
        rel = (max(seg_peaks) - p_min) / float(p_span) if seg_peaks else 0.25

        if bar == 0 and not seg_peaks:
            name, tex, dyn, dens, rub, ped, harm = (
                "intro",
                "intimate_shell_pad",
                "pp",
                0.7,
                0.024,
                108,
                False,
            )
        elif end_b == total_bars - 1 and pos >= 0.80 and not seg_peaks:
            name, tex, dyn, dens, rub, ped, harm = (
                "outro",
                "dissolving_coda",
                "pp",
                0.6,
                0.036,
                118,
                False,
            )
        elif end_b == total_bars - 1 and pos >= 0.82:
            name, tex, dyn, dens, rub, ped, harm = (
                "outro",
                "dissolving_coda",
                "p",
                0.75,
                0.032,
                116,
                True,
            )
        elif rel >= 0.72:
            if style == ArrangementStyle.VIRTUOSO:
                tex = "virtuoso_wide_arp"
            elif style == ArrangementStyle.POP:
                tex = "chorus_octave_bass_wave"
            else:
                tex = "lush_sweeping_16th" if pos >= 0.5 else "chorus_octave_bass_wave"
            name, dyn, dens, rub, ped, harm = "chorus", "f", 1.15, 0.022, 104, True
        elif rel >= 0.45:
            tex = (
                "neo_soul_syncopated_walk"
                if style == ArrangementStyle.POP
                else "prechorus_rising_pulse"
            )
            name, dyn, dens, rub, ped, harm = "prechorus", "mf", 1.0, 0.020, 94, True
        elif pos >= 0.55 and rel < 0.30:
            name, tex, dyn, dens, rub, ped, harm = (
                "bridge",
                "bridge_sparse_bells",
                "p",
                0.75,
                0.028,
                102,
                False,
            )
        else:
            tex = (
                "intimate_shell_pad"
                if style == ArrangementStyle.MINIMAL
                else ("rnb_jazz_shell_9th" if pos < 0.3 else "ballad_1_5_8_10_arp")
            )
            name, dyn, dens, rub, ped, harm = "verse", "mp", 0.9, 0.020, 90, True

        plans.append(
            SectionPlan(
                name=name,
                start_bar=bar,
                end_bar=end_b,
                texture=tex,
                dynamic=dyn,
                density=dens,
                rubato_pct=rub,
                pedal_depth=ped,
                rh_harmony=harm,
            )
        )
        bar = end_b + 1

    return plans
