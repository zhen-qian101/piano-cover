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

    # CC64 sustain pedal events on LH track (applies across grand piano channel playback).
    for pedal in sorted(arrangement.pedal_events, key=lambda p: p.start):
        lh_inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=int(pedal.value), time=float(pedal.start))
        )
        lh_inst.control_changes.append(
            pretty_midi.ControlChange(
                number=64, value=0, time=float(max(pedal.start + 0.05, pedal.end))
            )
        )

    pm.instruments.append(rh_inst)
    pm.instruments.append(lh_inst)
    pm.write(str(output_path))
    return output_path
