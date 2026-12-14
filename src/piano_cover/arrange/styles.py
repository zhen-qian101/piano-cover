"""Chord voicing and idiomatic piano accompaniment pattern generators."""

from __future__ import annotations

from piano_cover.models import (
    ArrangementStyle,
    ChordEvent,
    Difficulty,
    NoteEvent,
    clamp_piano_pitch,
)

STYLE_DESCRIPTIONS: dict[ArrangementStyle, str] = {
    ArrangementStyle.BALLAD: "Rolling 8th-note 1-5-8-10 arpeggios with warm legato pedal.",
    ArrangementStyle.POP: "Rhythmic root-fifth-octave pulse with syncopated chord hits.",
    ArrangementStyle.CLASSICAL: "Alberti bass (1-5-3-5) accompaniment with balanced phrasing.",
    ArrangementStyle.MINIMAL: "Sustained root-fifth/shell chords for uncluttered modern tone.",
    ArrangementStyle.VIRTUOSO: "Sweeping wide arpeggios, octave bass, and RH melody doubling.",
}

CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "7": (0, 4, 7, 10),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
}


def chord_to_midi_pitches(chord: ChordEvent, octave: int = 3) -> list[int]:
    """Return sorted MIDI pitches realizing `chord` near `octave` (default C3=48)."""
    base = 12 * (octave + 1) + (chord.root_pc % 12)
    intervals = CHORD_INTERVALS.get(chord.quality, CHORD_INTERVALS["maj"])
    pitches = [clamp_piano_pitch(base + iv) for iv in intervals]

    # Put explicit slash bass note below the chord root when present.
    if chord.bass_pc is not None and chord.bass_pc != chord.root_pc:
        bass = 12 * octave + (chord.bass_pc % 12)
        while bass >= pitches[0]:
            bass -= 12
        pitches.insert(0, clamp_piano_pitch(bass))
    return sorted(pitches)


def _beats_per_measure(time_signature: str) -> int:
    try:
        num = int(time_signature.split("/")[0])
        return max(2, min(12, num))
    except Exception:
        return 4


def _voicing_for_pattern(chord: ChordEvent) -> tuple[int, int, int, int]:
    """Return (root, fifth, octave_or_seventh, tenth_or_third) in comfortable LH register."""
    root_pc = chord.bass_pc if chord.bass_pc is not None else chord.root_pc
    # Place LH root between C2 (36) and B2 (47).
    root = 36 + (root_pc % 12)
    intervals = CHORD_INTERVALS.get(chord.quality, CHORD_INTERVALS["maj"])
    third_iv = intervals[1] if len(intervals) > 1 else 4
    fifth_iv = intervals[2] if len(intervals) > 2 else 7

    third_above_root = 36 + ((chord.root_pc + third_iv) % 12)
    while third_above_root < root + 12:
        third_above_root += 12
    # Keep tenth below E4 (64) to avoid colliding with RH melody.
    if third_above_root > 64:
        third_above_root -= 12

    fifth = root + fifth_iv
    octave = root + 12
    return (
        clamp_piano_pitch(root),
        clamp_piano_pitch(fifth),
        clamp_piano_pitch(octave),
        clamp_piano_pitch(third_above_root),
    )


def _emit_step_pattern(
    chord: ChordEvent,
    beat_sec: float,
    subdiv: float,
    pitches_seq: list[int],
    hold_ratio: float,
    base_vel: int,
) -> list[NoteEvent]:
    """Tile a sequence of pitches across `chord` at `subdiv` beats per step."""
    notes: list[NoteEvent] = []
    step_sec = beat_sec * subdiv
    if step_sec <= 0.04 or chord.end <= chord.start:
        return notes
    t = chord.start
    idx = 0
    while t < chord.end - 0.04:
        pitch = pitches_seq[idx % len(pitches_seq)]
        dur = min(step_sec * hold_ratio, chord.end - t)
        vel = base_vel + (10 if idx % len(pitches_seq) == 0 else -4)
        notes.append(
            NoteEvent(
                pitch=pitch,
                start=t,
                end=max(t + 0.05, t + dur),
                velocity=max(30, min(115, vel)),
                hand="LH",
            )
        )
        t += step_sec
        idx += 1
    return notes


def realize_accompaniment(
    chords: list[ChordEvent],
    tempo_bpm: float,
    time_signature: str,
    style: ArrangementStyle,
    difficulty: Difficulty,
) -> list[NoteEvent]:
    """Generate idiomatic Left-Hand piano accompaniment for a chord progression."""
    if not chords:
        return []

    beat_sec = 60.0 / max(20.0, tempo_bpm)
    beats_per_bar = _beats_per_measure(time_signature)
    lh_notes: list[NoteEvent] = []

    for chord in chords:
        root, fifth, octave, tenth = _voicing_for_pattern(chord)
        triad = chord_to_midi_pitches(chord, octave=3)
        # Keep triad comfortably under C4 (60) for accompaniment clarity.
        triad = [clamp_piano_pitch(p - 12 if p >= 64 else p) for p in triad]

        if difficulty == Difficulty.BEGINNER:
            # Playable sustained root or root+fifth dyads.
            end = max(chord.start + 0.1, chord.end - 0.03)
            bar_sec = beat_sec * beats_per_bar
            t = chord.start
            while t < end - 0.05:
                seg_end = min(end, t + bar_sec)
                lh_notes.append(NoteEvent(pitch=root, start=t, end=seg_end, velocity=64, hand="LH"))
                if style != ArrangementStyle.MINIMAL:
                    lh_notes.append(
                        NoteEvent(pitch=fifth, start=t, end=seg_end, velocity=56, hand="LH")
                    )
                t = seg_end
            continue

        if style == ArrangementStyle.MINIMAL:
            end = max(chord.start + 0.1, chord.end - 0.02)
            shell = (
                [root, fifth] if difficulty == Difficulty.INTERMEDIATE else [root, fifth, octave]
            )
            for i, p in enumerate(shell):
                lh_notes.append(
                    NoteEvent(
                        pitch=p,
                        start=chord.start,
                        end=end,
                        velocity=60 - i * 4,
                        hand="LH",
                    )
                )

        elif style == ArrangementStyle.BALLAD:
            subdiv = 0.5 if difficulty == Difficulty.INTERMEDIATE else 0.25
            seq = (
                [root, fifth, octave, tenth]
                if difficulty == Difficulty.INTERMEDIATE
                else [root, fifth, octave, tenth, octave, fifth]
            )
            lh_notes.extend(
                _emit_step_pattern(
                    chord, beat_sec, subdiv=subdiv, pitches_seq=seq, hold_ratio=1.6, base_vel=64
                )
            )

        elif style == ArrangementStyle.POP:
            # Bass hit on beats, light upper chord on offbeats.
            t = chord.start
            idx = 0
            while t < chord.end - 0.04:
                step_end = min(chord.end - 0.02, t + beat_sec)
                if idx % 2 == 0:
                    lh_notes.append(
                        NoteEvent(pitch=root, start=t, end=step_end, velocity=76, hand="LH")
                    )
                    if difficulty == Difficulty.ADVANCED:
                        lh_notes.append(
                            NoteEvent(pitch=octave, start=t, end=step_end, velocity=66, hand="LH")
                        )
                else:
                    for p in triad[:2]:
                        lh_notes.append(
                            NoteEvent(
                                pitch=p,
                                start=t,
                                end=max(t + 0.08, step_end - beat_sec * 0.15),
                                velocity=58,
                                hand="LH",
                            )
                        )
                # Offbeat eighth chord push for rhythmic feel.
                off = t + beat_sec * 0.5
                if off < chord.end - 0.08:
                    lh_notes.append(
                        NoteEvent(
                            pitch=fifth,
                            start=off,
                            end=min(chord.end - 0.02, off + beat_sec * 0.4),
                            velocity=54,
                            hand="LH",
                        )
                    )
                t += beat_sec
                idx += 1

        elif style == ArrangementStyle.CLASSICAL:
            # Alberti bass: root - fifth - third - fifth.
            alberti_third = clamp_piano_pitch(tenth - 12 if tenth - root > 12 else tenth)
            seq = [root, fifth, alberti_third, fifth]
            subdiv = 0.5 if difficulty == Difficulty.INTERMEDIATE else 0.25
            lh_notes.extend(
                _emit_step_pattern(
                    chord, beat_sec, subdiv=subdiv, pitches_seq=seq, hold_ratio=0.95, base_vel=62
                )
            )

        elif style == ArrangementStyle.VIRTUOSO:
            # Octave bass anchor + sweeping arpeggio figure.
            seq = [root, octave, fifth, tenth, clamp_piano_pitch(octave + 7), tenth, fifth]
            subdiv = 0.25 if difficulty == Difficulty.ADVANCED else 0.5
            lh_notes.extend(
                _emit_step_pattern(
                    chord, beat_sec, subdiv=subdiv, pitches_seq=seq, hold_ratio=1.25, base_vel=70
                )
            )
            # Low octave reinforcement on chord attack.
            low_oct = clamp_piano_pitch(root - 12)
            if low_oct < root:
                lh_notes.append(
                    NoteEvent(
                        pitch=low_oct,
                        start=chord.start,
                        end=min(chord.end - 0.02, chord.start + beat_sec * 0.9),
                        velocity=80,
                        hand="LH",
                    )
                )

    return sorted(lh_notes, key=lambda n: (n.start, n.pitch))
