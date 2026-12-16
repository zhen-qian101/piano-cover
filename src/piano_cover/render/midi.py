"""2-track Grand Piano MIDI writer with CC64 sustain pedal control changes."""

from __future__ import annotations

from pathlib import Path

import pretty_midi

from piano_cover.models import PianoArrangement


def write_midi(arrangement: PianoArrangement, output_path: Path) -> Path:
    """Write a clean 2-track Acoustic Grand Piano MIDI file (RH + LH + CC64 pedal)."""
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
    for n in arrangement.rh_notes:
        end = max(n.start + 0.03, n.end)
        rh_inst.notes.append(
            pretty_midi.Note(
                velocity=int(n.velocity),
                pitch=int(n.pitch),
                start=float(n.start),
                end=float(end),
            )
        )

    lh_inst = pretty_midi.Instrument(program=0, is_drum=False, name="Left Hand")
    for n in arrangement.lh_notes:
        end = max(n.start + 0.03, n.end)
        lh_inst.notes.append(
            pretty_midi.Note(
                velocity=int(n.velocity),
                pitch=int(n.pitch),
                start=float(n.start),
                end=float(end),
            )
        )

    # Continuous CC64 sustain pedal events on BOTH tracks (skip redundant zero when touching/overlapping).
    pedals = sorted(arrangement.pedal_events, key=lambda p: (p.start, p.end))
    for idx, pedal in enumerate(pedals):
        p_start = max(0.0, float(pedal.start))
        p_end = float(max(p_start + 0.02, pedal.end))
        p_val = max(0, min(127, int(pedal.value)))
        touches_next = idx + 1 < len(pedals) and pedals[idx + 1].start <= p_end + 0.004
        for inst in (rh_inst, lh_inst):
            inst.control_changes.append(
                pretty_midi.ControlChange(number=64, value=p_val, time=p_start)
            )
            if not touches_next:
                inst.control_changes.append(
                    pretty_midi.ControlChange(number=64, value=0, time=p_end)
                )

    # CC67 una corda soft pedal events on BOTH tracks.
    soft_pedals = sorted(arrangement.soft_pedal_events, key=lambda p: (p.start, p.end))
    for idx, pedal in enumerate(soft_pedals):
        p_start = max(0.0, float(pedal.start))
        p_end = float(max(p_start + 0.05, pedal.end))
        p_val = max(0, min(127, int(pedal.value)))
        touches_next = idx + 1 < len(soft_pedals) and soft_pedals[idx + 1].start <= p_end + 0.004
        for inst in (rh_inst, lh_inst):
            inst.control_changes.append(
                pretty_midi.ControlChange(number=67, value=p_val, time=p_start)
            )
            if not touches_next:
                inst.control_changes.append(
                    pretty_midi.ControlChange(number=67, value=0, time=p_end)
                )

    pm.instruments.append(rh_inst)
    pm.instruments.append(lh_inst)
    pm.write(str(output_path))
    return output_path
