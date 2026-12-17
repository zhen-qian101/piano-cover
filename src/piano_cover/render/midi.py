"""2-track Grand Piano MIDI writer with CC64 sustain pedal control changes."""

from __future__ import annotations

from pathlib import Path

import pretty_midi

from piano_cover.models import PianoArrangement


def _append_hand_notes(inst: pretty_midi.Instrument, notes: list) -> None:
    """Append notes to a track while trimming same-pitch overlaps that would choke re-strikes."""
    ordered = sorted(notes, key=lambda n: (float(n.start), int(n.pitch), -int(n.velocity)))
    last_by_pitch: dict[int, pretty_midi.Note] = {}
    for n in ordered:
        pitch = max(21, min(108, int(n.pitch)))
        vel = max(1, min(127, int(n.velocity)))
        start = max(0.0, float(n.start))
        end = max(start + 0.03, float(n.end))
        prev = last_by_pitch.get(pitch)
        if prev is not None:
            if abs(start - prev.start) < 1e-4:
                # Duplicate simultaneous note on same pitch/track: keep higher velocity & longer end.
                prev.velocity = max(prev.velocity, vel)
                prev.end = max(prev.end, end)
                continue
            if prev.end > start - 0.005:
                prev.end = max(prev.start + 0.015, start - 0.005)
        pm_note = pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end)
        inst.notes.append(pm_note)
        last_by_pitch[pitch] = pm_note


def _append_pedal_ccs(
    instruments: tuple[pretty_midi.Instrument, ...],
    events: list,
    cc_number: int,
    min_dur: float,
) -> None:
    """Emit monotonic non-overlapping MIDI CC press/release events on all given tracks."""
    ordered = sorted(events, key=lambda p: (float(p.start), float(p.end)))
    if not ordered:
        return
    # Merge/trim out-of-order overlaps so an earlier release never cuts off a later press.
    cleaned: list[tuple[float, float, int]] = []
    for pedal in ordered:
        p_start = max(0.0, float(pedal.start))
        p_end = float(max(p_start + min_dur, float(pedal.end)))
        p_val = max(0, min(127, int(pedal.value)))
        if cleaned and p_start < cleaned[-1][1]:
            prev_s, _prev_e, prev_v = cleaned[-1]
            cleaned[-1] = (prev_s, max(prev_s + min_dur, p_start), prev_v)
        cleaned.append((p_start, p_end, p_val))

    for idx, (p_start, p_end, p_val) in enumerate(cleaned):
        touches_next = idx + 1 < len(cleaned) and cleaned[idx + 1][0] <= p_end + 0.004
        for inst in instruments:
            inst.control_changes.append(
                pretty_midi.ControlChange(number=cc_number, value=p_val, time=p_start)
            )
            if not touches_next:
                inst.control_changes.append(
                    pretty_midi.ControlChange(number=cc_number, value=0, time=p_end)
                )


def write_midi(arrangement: PianoArrangement, output_path: Path) -> Path:
    """Write a clean 2-track Acoustic Grand Piano MIDI file (RH + LH + CC64/CC67 pedal)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(arrangement.tempo_bpm))

    # Time signature header.
    try:
        num_str, den_str = arrangement.time_signature.split("/")
        pm.time_signature_changes.append(
            pretty_midi.TimeSignature(numerator=int(num_str), denominator=int(den_str), time=0.0)
        )
    except Exception:
        pm.time_signature_changes.append(
            pretty_midi.TimeSignature(numerator=4, denominator=4, time=0.0)
        )

    rh_inst = pretty_midi.Instrument(program=0, is_drum=False, name="Right Hand")
    _append_hand_notes(rh_inst, arrangement.rh_notes)

    lh_inst = pretty_midi.Instrument(program=0, is_drum=False, name="Left Hand")
    _append_hand_notes(lh_inst, arrangement.lh_notes)

    # Continuous CC64 sustain pedal & CC67 una corda events on BOTH tracks.
    _append_pedal_ccs((rh_inst, lh_inst), arrangement.pedal_events, cc_number=64, min_dur=0.02)
    _append_pedal_ccs((rh_inst, lh_inst), arrangement.soft_pedal_events, cc_number=67, min_dur=0.05)

    for inst in (rh_inst, lh_inst):
        inst.control_changes.sort(key=lambda cc: (cc.time, cc.number))

    pm.instruments.append(rh_inst)
    pm.instruments.append(lh_inst)
    pm.write(str(output_path))
    return output_path
