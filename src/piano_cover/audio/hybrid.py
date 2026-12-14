"""Default local audio-to-piano pipeline (`hybrid` engine).

Combines stem/HPSS separation -> beat tracking -> F0 melody extraction + beat-sync
chroma-Viterbi chord estimation -> symbolic `PianoArranger`.
"""

from __future__ import annotations

from pathlib import Path

import librosa

from piano_cover.arrange.arranger import PianoArranger
from piano_cover.audio.beats import detect_beats
from piano_cover.audio.chords import estimate_chords
from piano_cover.audio.stems import separate_stems
from piano_cover.audio.transcribe import transcribe_melody_from_audio
from piano_cover.models import (
    ChordEvent,
    ConversionOptions,
    NoteEvent,
    PianoArrangement,
    SongMetadata,
)


def _estimate_key_from_chords(chords: list[ChordEvent]) -> str:
    if not chords:
        return "C"
    # Weight each chord's root by its total duration.
    durations: dict[tuple[int, bool], float] = {}
    for c in chords:
        is_min = c.quality in {"min", "m7", "dim"}
        key = (c.root_pc, is_min)
        durations[key] = durations.get(key, 0.0) + c.duration
    root_pc, is_min = max(durations.items(), key=lambda kv: kv[1])[0]
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    return f"{names[root_pc]}{'m' if is_min else ''}"


def audio_to_piano_arrangement(
    audio_path: Path,
    options: ConversionOptions | None = None,
    metadata: SongMetadata | None = None,
    work_dir: Path | None = None,
) -> PianoArrangement:
    """Convert a local audio file into a playable `PianoArrangement`."""
    opts = options or ConversionOptions()
    audio_path = Path(audio_path)
    meta = metadata or SongMetadata(
        title=audio_path.stem.replace("_", " ").title(),
        source=str(audio_path),
    )

    melody_path = audio_path
    harmony_path = audio_path
    if work_dir is not None:
        stems = separate_stems(audio_path, work_dir / "stems", backend=opts.stem_backend)
        if stems.vocals is not None and stems.vocals.exists():
            melody_path = stems.vocals
        if stems.full_harmonic is not None and stems.full_harmonic.exists():
            harmony_path = stems.full_harmonic

    y_harm, sr = librosa.load(str(harmony_path), sr=22050, mono=True)
    y_mel = (
        y_harm
        if melody_path == harmony_path
        else librosa.load(str(melody_path), sr=22050, mono=True)[0]
    )

    tempo_bpm, beat_times, _ = detect_beats(harmony_path, sr=sr)
    chords = estimate_chords(y_harm, sr=sr, beat_times=beat_times)
    melody = transcribe_melody_from_audio(y_mel, sr=sr, beat_times=beat_times)

    # Ensure even very quiet/pure-chord audio clips yield a musical right-hand line.
    if not melody and chords:
        melody = [
            NoteEvent(
                pitch=60 + ((c.root_pc + (3 if c.quality in {"min", "m7", "dim"} else 4)) % 12),
                start=c.start,
                end=c.end,
                velocity=72,
                hand="RH",
            )
            for c in chords
        ]

    key_sig = _estimate_key_from_chords(chords)
    if meta.duration_sec is None:
        meta = meta.model_copy(update={"duration_sec": len(y_harm) / max(1, sr)})

    arranger = PianoArranger()
    return arranger.arrange_lead_sheet(
        melody=melody,
        chords=chords,
        tempo_bpm=tempo_bpm,
        time_signature="4/4",
        key_signature=key_sig,
        options=opts,
        metadata=meta,
    )
