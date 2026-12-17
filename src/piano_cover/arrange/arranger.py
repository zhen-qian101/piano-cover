"""High-level `PianoArranger` converting lead sheets, scores, or piano tracks."""

from __future__ import annotations

import math

from piano_cover.arrange.hands import (
    enforce_hand_span,
    group_onset_clusters,
    split_hands,
    transpose_notes,
)
from piano_cover.arrange.styles import realize_accompaniment
from piano_cover.models import (
    ArrangementStyle,
    ChordEvent,
    ConversionOptions,
    Difficulty,
    NoteEvent,
    PedalEvent,
    PianoArrangement,
    SongMetadata,
    clamp_piano_pitch,
)

# Simple major-scale pitch-class -> diatonic triad quality map relative to key tonic.
_DIATONIC_MAJOR = {0: "maj", 2: "min", 4: "min", 5: "maj", 7: "maj", 9: "min", 11: "dim"}
_DIATONIC_MINOR = {0: "min", 2: "dim", 3: "maj", 5: "min", 7: "min", 8: "maj", 10: "maj"}
_PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_KEY_TO_PC = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}


def _parse_key(key_signature: str) -> tuple[int, bool]:
    ks = (key_signature or "C").strip()
    is_minor = ks.endswith("m") and not ks.lower().endswith("maj")
    tonic = ks[:-1] if is_minor else ks
    tonic = tonic.replace("major", "").replace("minor", "").replace("-", "B").strip().upper()
    return _KEY_TO_PC.get(tonic, 0), is_minor


def _infer_chords_from_melody(
    melody: list[NoteEvent],
    tempo_bpm: float,
    key_signature: str,
    beats_per_chord: int = 4,
) -> list[ChordEvent]:
    """Infer simple diatonic triads per measure from melody pitch histogram."""
    if not melody:
        return []
    tonic_pc, is_minor = _parse_key(key_signature)
    diatonic = _DIATONIC_MINOR if is_minor else _DIATONIC_MAJOR
    chord_sec = (60.0 / max(20.0, tempo_bpm)) * beats_per_chord
    total_end = max(n.end for n in melody)
    num_chords = max(1, math.ceil(total_end / chord_sec))

    chords: list[ChordEvent] = []
    for i in range(num_chords):
        start = i * chord_sec
        end = min(total_end, (i + 1) * chord_sec)
        if end <= start:
            continue
        seg = [n for n in melody if n.start < end and n.end > start]
        if not seg:
            root_pc = tonic_pc
            quality = "min" if is_minor else "maj"
        else:
            best_score = -1.0
            root_pc = tonic_pc
            quality = "min" if is_minor else "maj"
            for rel, qual in diatonic.items():
                cand_root = (tonic_pc + rel) % 12
                intervals = (0, 3, 7) if qual in {"min", "dim"} else (0, 4, 7)
                if qual == "dim":
                    intervals = (0, 3, 6)
                pcs = {(cand_root + iv) % 12 for iv in intervals}
                score = sum(
                    min(n.end, end) - max(n.start, start) for n in seg if (n.pitch % 12) in pcs
                )
                # Gentle preference for tonic chord on phrase starts.
                if rel == 0 and i == 0:
                    score += 0.25
                if score > best_score:
                    best_score = score
                    root_pc = cand_root
                    quality = qual

        suffix = {"maj": "", "min": "m", "dim": "dim"}.get(quality, "")
        chords.append(
            ChordEvent(
                start=start,
                end=end,
                root_pc=root_pc,
                quality=quality,
                symbol=f"{_PC_NAMES[root_pc]}{suffix}",
                bass_pc=root_pc,
            )
        )
    return chords


def _generate_pedal_events(
    chords: list[ChordEvent],
    fallback_end: float,
    tempo_bpm: float,
) -> list[PedalEvent]:
    """Generate smooth sustain pedal (CC64) press/release segments on chord boundaries."""
    if chords:
        return [
            PedalEvent(
                start=c.start,
                end=max(c.start + 0.1, c.end - 0.04),
                value=127,
            )
            for c in chords
            if c.end > c.start + 0.1
        ]
    if fallback_end <= 0.2:
        return []
    bar_sec = (60.0 / max(20.0, tempo_bpm)) * 4.0
    events: list[PedalEvent] = []
    t = 0.0
    while t < fallback_end - 0.1:
        end = min(fallback_end, t + bar_sec)
        events.append(PedalEvent(start=t, end=max(t + 0.08, end - 0.04), value=127))
        t = end
    return events


def _apply_musical_dynamics(
    notes: list[NoteEvent],
    tempo_bpm: float,
    is_melody: bool,
) -> list[NoteEvent]:
    """Apply subtle downbeat accents and gentle melodic contour phrasing."""
    beat_sec = 60.0 / max(20.0, tempo_bpm)
    bar_sec = beat_sec * 4.0
    out: list[NoteEvent] = []
    for n in notes:
        pos_in_bar = (n.start % bar_sec) / max(1e-6, beat_sec)
        accent = 6 if pos_in_bar < 0.15 else (2 if abs(pos_in_bar - 2.0) < 0.15 else 0)
        base = n.velocity + (8 if is_melody else -6) + accent
        out.append(n.model_copy(update={"velocity": max(24, min(122, int(base)))}))
    return out


class PianoArranger:
    """Builds playable two-hand `PianoArrangement` objects from musical inputs."""

    def arrange_lead_sheet(
        self,
        melody: list[NoteEvent],
        chords: list[ChordEvent],
        tempo_bpm: float = 120.0,
        time_signature: str = "4/4",
        key_signature: str = "C",
        options: ConversionOptions | None = None,
        metadata: SongMetadata | None = None,
    ) -> PianoArrangement:
        """Arrange a melody + chord symbols into a full two-hand piano cover."""
        opts = options or ConversionOptions()
        meta = metadata or SongMetadata()

        rh = [n.model_copy(update={"hand": "RH"}) for n in melody]
        # Shift melody up into a singing piano register if it sits very low.
        if rh:
            median_pitch = sorted(n.pitch for n in rh)[len(rh) // 2]
            while median_pitch < 58:
                rh = [n.model_copy(update={"pitch": clamp_piano_pitch(n.pitch + 12)}) for n in rh]
                median_pitch += 12

        effective_chords = list(chords)
        if not effective_chords and rh:
            effective_chords = _infer_chords_from_melody(rh, tempo_bpm, key_signature)

        # Transpose melody and chords together.
        if opts.transpose:
            rh = transpose_notes(rh, opts.transpose)
            effective_chords = [
                c.model_copy(
                    update={
                        "root_pc": (c.root_pc + opts.transpose) % 12,
                        "bass_pc": (
                            (c.bass_pc + opts.transpose) % 12 if c.bass_pc is not None else None
                        ),
                    }
                )
                for c in effective_chords
            ]

        lh = realize_accompaniment(
            chords=effective_chords,
            tempo_bpm=tempo_bpm,
            time_signature=time_signature,
            style=opts.style,
            difficulty=opts.difficulty,
        )

        # Virtuoso/advanced RH octave doubling for melodic projection.
        if (
            opts.style == ArrangementStyle.VIRTUOSO
            and opts.difficulty == Difficulty.ADVANCED
            and opts.max_hand_span >= 12
        ):
            doubled: list[NoteEvent] = []
            for n in rh:
                low_p = n.pitch - 12
                if low_p >= 48:
                    doubled.append(
                        n.model_copy(update={"pitch": low_p, "velocity": max(40, n.velocity - 12)})
                    )
            rh.extend(doubled)

        rh = enforce_hand_span(rh, max_span=opts.max_hand_span, keep_top=True)
        lh = enforce_hand_span(lh, max_span=opts.max_hand_span, keep_top=False)

        rh = _apply_musical_dynamics(rh, tempo_bpm, is_melody=True)
        lh = _apply_musical_dynamics(lh, tempo_bpm, is_melody=False)

        total_end = max((n.end for n in (*rh, *lh)), default=0.0)
        pedals = _generate_pedal_events(effective_chords, total_end, tempo_bpm)

        return PianoArrangement(
            metadata=meta,
            tempo_bpm=tempo_bpm,
            time_signature=time_signature,
            key_signature=key_signature,
            rh_notes=sorted(rh, key=lambda n: (n.start, n.pitch)),
            lh_notes=sorted(lh, key=lambda n: (n.start, n.pitch)),
            chords=effective_chords,
            pedal_events=pedals,
        )

    def reduce_multi_part(
        self,
        all_notes: list[NoteEvent],
        tempo_bpm: float = 120.0,
        time_signature: str = "4/4",
        key_signature: str = "C",
        options: ConversionOptions | None = None,
        metadata: SongMetadata | None = None,
    ) -> PianoArrangement:
        """Reduce a multi-part / orchestral score into a playable two-hand reduction."""
        opts = options or ConversionOptions()
        meta = metadata or SongMetadata()

        max_voices = (
            2
            if opts.difficulty == Difficulty.BEGINNER
            else (4 if opts.difficulty == Difficulty.INTERMEDIATE else 6)
        )

        # Keep outer voices (melody + bass) plus most salient inner harmonic voices per onset.
        reduced: list[NoteEvent] = []
        for cluster in group_onset_clusters(all_notes, tolerance_sec=0.03):
            by_pitch: dict[int, NoteEvent] = {}
            for note in cluster:
                prev = by_pitch.get(note.pitch)
                if prev is None or note.velocity > prev.velocity:
                    by_pitch[note.pitch] = note
            uniq = sorted(by_pitch.values(), key=lambda n: n.pitch)
            if len(uniq) <= max_voices:
                reduced.extend(uniq)
                continue

            selected = [uniq[0], uniq[-1]]
            inner = sorted(
                uniq[1:-1],
                key=lambda n: (n.velocity, n.duration),
                reverse=True,
            )[: max(0, max_voices - 2)]
            selected.extend(inner)
            reduced.extend(sorted(selected, key=lambda n: n.pitch))

        if opts.transpose:
            reduced = transpose_notes(reduced, opts.transpose)

        rh, lh = split_hands(reduced, split_pitch=opts.split_pitch)
        rh = enforce_hand_span(rh, max_span=opts.max_hand_span, keep_top=True)
        lh = enforce_hand_span(lh, max_span=opts.max_hand_span, keep_top=False)

        rh = _apply_musical_dynamics(rh, tempo_bpm, is_melody=True)
        lh = _apply_musical_dynamics(lh, tempo_bpm, is_melody=False)
        total_end = max((n.end for n in (*rh, *lh)), default=0.0)
        pedals = _generate_pedal_events([], total_end, tempo_bpm)

        return PianoArrangement(
            metadata=meta,
            tempo_bpm=tempo_bpm,
            time_signature=time_signature,
            key_signature=key_signature,
            rh_notes=rh,
            lh_notes=lh,
            pedal_events=pedals,
        )

    def refine_piano(
        self,
        rh_notes: list[NoteEvent],
        lh_notes: list[NoteEvent],
        tempo_bpm: float = 120.0,
        time_signature: str = "4/4",
        key_signature: str = "C",
        options: ConversionOptions | None = None,
        metadata: SongMetadata | None = None,
        chords: list[ChordEvent] | None = None,
    ) -> PianoArrangement:
        """Clean, transpose, hand-span check, and add sustain pedal to a piano score."""
        opts = options or ConversionOptions()
        meta = metadata or SongMetadata()

        rh = transpose_notes(rh_notes, opts.transpose)
        lh = transpose_notes(lh_notes, opts.transpose)
        if not lh and rh:
            rh, lh = split_hands(rh, split_pitch=opts.split_pitch)
        else:
            rh = [n.model_copy(update={"hand": "RH"}) for n in rh]
            lh = [n.model_copy(update={"hand": "LH"}) for n in lh]

        rh = enforce_hand_span(rh, max_span=opts.max_hand_span, keep_top=True)
        lh = enforce_hand_span(lh, max_span=opts.max_hand_span, keep_top=False)
        total_end = max((n.end for n in (*rh, *lh)), default=0.0)
        effective_chords = chords or []
        pedals = _generate_pedal_events(effective_chords, total_end, tempo_bpm)

        return PianoArrangement(
            metadata=meta,
            tempo_bpm=tempo_bpm,
            time_signature=time_signature,
            key_signature=key_signature,
            rh_notes=rh,
            lh_notes=lh,
            chords=effective_chords,
            pedal_events=pedals,
        )
