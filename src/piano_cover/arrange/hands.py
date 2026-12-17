"""Hand assignment, hand-span playability enforcement, and safe transposition."""

from __future__ import annotations

from piano_cover.models import Hand, NoteEvent, clamp_piano_pitch


def transpose_notes(notes: list[NoteEvent], semitones: int) -> list[NoteEvent]:
    """Transpose notes by `semitones`, folding into the 88-key piano range [21, 108]."""
    if semitones == 0:
        return [n.model_copy() for n in notes]
    return [n.model_copy(update={"pitch": clamp_piano_pitch(n.pitch + semitones)}) for n in notes]


def group_onset_clusters(
    notes: list[NoteEvent], tolerance_sec: float = 0.03
) -> list[list[NoteEvent]]:
    """Group near-simultaneous notes into playable onset clusters."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    clusters: list[list[NoteEvent]] = [[ordered[0]]]
    for note in ordered[1:]:
        if note.start - clusters[-1][0].start <= tolerance_sec:
            clusters[-1].append(note)
        else:
            clusters.append([note])
    return clusters


def enforce_hand_span(
    notes: list[NoteEvent],
    max_span: int = 12,
    keep_top: bool = True,
    tolerance_sec: float = 0.03,
) -> list[NoteEvent]:
    """Ensure every simultaneous onset cluster fits within `max_span` semitones.

    Preserves the outer voice: highest note when `keep_top=True` (RH melody),
    or lowest note when `keep_top=False` (LH bass). Interior duplicate pitch
    classes are dropped first; remaining out-of-span notes are folded inward or
    dropped. Iterates to convergence so dropping an early cluster anchor cannot
    merge the remaining notes with a following cluster into a span > `max_span`.
    """
    if not notes:
        return []

    current = sorted((n.model_copy() for n in notes), key=lambda n: (n.start, n.pitch))
    for _pass in range(8):
        out: list[NoteEvent] = []
        for cluster in group_onset_clusters(current, tolerance_sec=tolerance_sec):
            # Deduplicate identical MIDI pitches within the same cluster, keeping strongest velocity.
            by_pitch: dict[int, NoteEvent] = {}
            for note in cluster:
                prev = by_pitch.get(note.pitch)
                if prev is None or note.velocity > prev.velocity:
                    by_pitch[note.pitch] = note
            uniq = sorted(by_pitch.values(), key=lambda n: n.pitch)

            if len(uniq) == 1:
                out.append(uniq[0].model_copy())
                continue

            if uniq[-1].pitch - uniq[0].pitch <= max_span:
                out.extend(n.model_copy() for n in uniq)
                continue

            anchor = uniq[-1] if keep_top else uniq[0]
            kept: list[NoteEvent] = [anchor.model_copy()]
            candidates = reversed(uniq[:-1]) if keep_top else uniq[1:]
            for cand in candidates:
                pitch = cand.pitch
                if keep_top:
                    while anchor.pitch - pitch > max_span and pitch + 12 < anchor.pitch:
                        pitch += 12
                    if (
                        anchor.pitch - pitch <= max_span
                        and pitch != anchor.pitch
                        and all(k.pitch != pitch for k in kept)
                    ):
                        kept.append(cand.model_copy(update={"pitch": clamp_piano_pitch(pitch)}))
                else:
                    while pitch - anchor.pitch > max_span and pitch - 12 > anchor.pitch:
                        pitch -= 12
                    if (
                        pitch - anchor.pitch <= max_span
                        and pitch != anchor.pitch
                        and all(k.pitch != pitch for k in kept)
                    ):
                        kept.append(cand.model_copy(update={"pitch": clamp_piano_pitch(pitch)}))

            out.extend(kept)

        nxt = sorted(out, key=lambda n: (n.start, n.pitch))
        all_ok = all(
            max(n.pitch for n in c) - min(n.pitch for n in c) <= max_span
            for c in group_onset_clusters(nxt, tolerance_sec=tolerance_sec)
        )
        if all_ok or [(n.start, n.pitch) for n in nxt] == [(n.start, n.pitch) for n in current]:
            return nxt
        current = nxt
    return current


def split_hands(
    notes: list[NoteEvent],
    split_pitch: int = 60,
    hysteresis: int = 4,
) -> tuple[list[NoteEvent], list[NoteEvent]]:
    """Split a polyphonic note stream into `(rh_notes, lh_notes)` with hysteresis.

    Uses cluster-aware heuristics so chords don't fracture awkwardly and sequential
    lines stay in the same hand across brief excursions around middle C.
    """
    if not notes:
        return [], []

    rh: list[NoteEvent] = []
    lh: list[NoteEvent] = []
    last_single_hand: Hand = "RH"

    for cluster in group_onset_clusters(notes):
        pitches = sorted(cluster, key=lambda n: n.pitch)
        if len(pitches) == 1:
            note = pitches[0]
            if note.pitch >= split_pitch + hysteresis:
                hand: Hand = "RH"
            elif note.pitch <= split_pitch - hysteresis:
                hand = "LH"
            else:
                hand = (
                    last_single_hand
                    if abs(note.pitch - split_pitch) <= hysteresis
                    else ("RH" if note.pitch >= split_pitch else "LH")
                )
            last_single_hand = hand
            target = rh if hand == "RH" else lh
            target.append(note.model_copy(update={"hand": hand}))
            continue

        # Multi-note cluster: always anchor top note in RH and lowest note in LH
        # when the cluster spans well across the split point.
        low, high = pitches[0].pitch, pitches[-1].pitch
        if high <= split_pitch - 2:
            lh.extend(n.model_copy(update={"hand": "LH"}) for n in pitches)
        elif low >= split_pitch + 2:
            rh.extend(n.model_copy(update={"hand": "RH"}) for n in pitches)
        else:
            midpoint = (low + high) / 2.0
            rh_pivot = max(split_pitch - 3, min(split_pitch + 3, midpoint))
            cluster_rh: list[NoteEvent] = []
            cluster_lh: list[NoteEvent] = []
            for n in pitches:
                if n.pitch >= rh_pivot:
                    cluster_rh.append(n.model_copy(update={"hand": "RH"}))
                else:
                    cluster_lh.append(n.model_copy(update={"hand": "LH"}))
            if not cluster_rh:
                moved = cluster_lh.pop()
                cluster_rh.append(moved.model_copy(update={"hand": "RH"}))
            if not cluster_lh and high - low > 12:
                moved = cluster_rh.pop(0)
                cluster_lh.append(moved.model_copy(update={"hand": "LH"}))
            rh.extend(cluster_rh)
            lh.extend(cluster_lh)

    rh.sort(key=lambda n: (n.start, n.pitch))
    lh.sort(key=lambda n: (n.start, n.pitch))
    return rh, lh
