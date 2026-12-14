"""Shared offline fixtures for piano-cover tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def lead_sheet_musicxml(tmp_path: Path) -> Path:
    """Create a 4-bar C-major lead sheet MusicXML with melody + chord symbols."""
    from music21 import clef, harmony, key, metadata, meter, note, stream, tempo

    score = stream.Score()
    score.metadata = metadata.Metadata(title="Sunrise Sketch", composer="Test Composer")

    part = stream.Part(id="Melody")
    part.partName = "Melody"
    part.append(clef.TrebleClef())
    part.append(key.Key("C"))
    part.append(meter.TimeSignature("4/4"))
    part.append(tempo.MetronomeMark(number=100))

    bars = [
        ("C", [("E5", 1.0), ("G5", 1.0), ("E5", 1.0), ("C5", 1.0)]),
        ("Am", [("A4", 1.0), ("C5", 1.0), ("E5", 1.5), ("D5", 0.5)]),
        ("F", [("C5", 1.0), ("A4", 1.0), ("F4", 1.0), ("A4", 1.0)]),
        ("G7", [("B4", 1.0), ("D5", 1.0), ("G5", 2.0)]),
    ]
    for chord_fig, mel in bars:
        m = stream.Measure()
        m.append(harmony.ChordSymbol(chord_fig))
        for pitch_name, q_len in mel:
            m.append(note.Note(pitch_name, quarterLength=q_len))
        part.append(m)

    score.append(part)
    out = tmp_path / "sunrise_sketch.musicxml"
    score.write("musicxml", fp=str(out))
    return out


@pytest.fixture
def satb_musicxml(tmp_path: Path) -> Path:
    """Create a 4-part SATB MusicXML score for orchestral/ensemble reduction tests."""
    from music21 import clef, key, metadata, meter, note, stream, tempo

    score = stream.Score()
    score.metadata = metadata.Metadata(title="Four Part Chorale", composer="Test Arranger")

    voices = [
        ("Soprano", clef.TrebleClef(), [("G5", 2.0), ("F5", 2.0), ("E5", 4.0)]),
        ("Alto", clef.TrebleClef(), [("E5", 2.0), ("D5", 2.0), ("C5", 4.0)]),
        ("Tenor", clef.TrebleClef(), [("C4", 2.0), ("B3", 2.0), ("G3", 4.0)]),
        ("Bass", clef.BassClef(), [("C2", 2.0), ("G2", 2.0), ("C3", 4.0)]),
    ]
    for name, cl, notes_seq in voices:
        part = stream.Part(id=name)
        part.partName = name
        part.append(cl)
        part.append(key.Key("C"))
        part.append(meter.TimeSignature("4/4"))
        if name == "Soprano":
            part.append(tempo.MetronomeMark(number=96))
        for p, q in notes_seq:
            part.append(note.Note(p, quarterLength=q))
        part.makeMeasures(inPlace=True)
        score.append(part)

    out = tmp_path / "satb_chorale.musicxml"
    score.write("musicxml", fp=str(out))
    return out


@pytest.fixture
def synthetic_song_wav(tmp_path: Path) -> Path:
    """Create a clean 4-second stereo WAV with C-major chord bed and E5-F5-G5-E5 melody."""
    sr = 22050
    duration = 4.0
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)

    # C major -> G major chord bed
    c_freqs = [130.81, 164.81, 196.00, 261.63]
    g_freqs = [196.00, 246.94, 293.66, 392.00]
    bed = np.zeros_like(t)
    mask1 = t < 2.0
    mask2 = t >= 2.0
    for f in c_freqs:
        bed[mask1] += 0.08 * np.sin(2.0 * np.pi * f * t[mask1])
    for f in g_freqs:
        bed[mask2] += 0.08 * np.sin(2.0 * np.pi * f * t[mask2])

    # Clear melody line with gentle beat pulses so beat tracker finds tempo cleanly.
    mel_notes = [(0.0, 1.0, 659.25), (1.0, 2.0, 698.46), (2.0, 3.0, 783.99), (3.0, 4.0, 659.25)]
    mel = np.zeros_like(t)
    for t0, t1, f in mel_notes:
        m = (t >= t0) & (t < t1)
        local_t = t[m] - t0
        env = np.minimum(1.0, local_t / 0.02) * np.exp(-1.5 * local_t)
        mel[m] += 0.35 * env * np.sin(2.0 * np.pi * f * local_t)

    # Soft rhythmic pulse at 120 BPM (every 0.5s)
    pulse = np.zeros_like(t)
    for beat_t in np.arange(0.0, duration, 0.5):
        m = (t >= beat_t) & (t < beat_t + 0.05)
        local_t = t[m] - beat_t
        pulse[m] += 0.25 * np.exp(-60.0 * local_t) * np.sin(2.0 * np.pi * 110.0 * local_t)

    mono = np.clip(bed + mel + pulse, -0.95, 0.95).astype(np.float32)
    stereo = np.stack([mono, mono], axis=1)
    out = tmp_path / "synthetic_song.wav"
    sf.write(str(out), stereo, sr)
    return out
