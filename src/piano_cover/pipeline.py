"""End-to-end orchestration pipeline converting any supported input to a piano cover."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from piano_cover.arrange.arranger import PianoArranger
from piano_cover.audio.hybrid import audio_to_piano_arrangement
from piano_cover.audio.pop2piano import generate_pop2piano_midi
from piano_cover.audio.transcribe import transcribe_solo_piano_transkun
from piano_cover.ingest.media import detect_input_type, download_url_audio, extract_audio
from piano_cover.ingest.score import load_symbolic_score
from piano_cover.models import (
    AudioEngine,
    ConversionOptions,
    ConversionResult,
    InputType,
    PianoArrangement,
    SongMetadata,
)
from piano_cover.omr.recognizer import run_omr
from piano_cover.render.audio import encode_audio, render_midi_to_wav
from piano_cover.render.midi import write_midi
from piano_cover.render.sheet import render_sheet_music
from piano_cover.render.video import render_pianoroll_video


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("._-")
    return slug[:80] or "piano_cover"


def _arrange_from_symbolic(
    score_path: Path, options: ConversionOptions
) -> tuple[PianoArrangement, str]:
    parsed = load_symbolic_score(score_path)
    arranger = PianoArranger()
    if parsed.kind == "lead_sheet":
        arr = arranger.arrange_lead_sheet(
            melody=parsed.melody_notes,
            chords=parsed.chords,
            tempo_bpm=parsed.tempo_bpm,
            time_signature=parsed.time_signature,
            key_signature=parsed.key_signature,
            options=options,
            metadata=parsed.metadata,
        )
        return arr, f"symbolic:lead_sheet ({options.style.value})"
    if parsed.kind == "piano":
        arr = arranger.refine_piano(
            rh_notes=parsed.rh_notes,
            lh_notes=parsed.lh_notes,
            tempo_bpm=parsed.tempo_bpm,
            time_signature=parsed.time_signature,
            key_signature=parsed.key_signature,
            options=options,
            metadata=parsed.metadata,
            chords=parsed.chords,
        )
        return arr, "symbolic:piano_refine"
    arr = arranger.reduce_multi_part(
        all_notes=parsed.all_notes,
        tempo_bpm=parsed.tempo_bpm,
        time_signature=parsed.time_signature,
        key_signature=parsed.key_signature,
        options=options,
        metadata=parsed.metadata,
    )
    return arr, f"symbolic:multi_part_reduction ({options.difficulty.value})"


def convert_song(
    source: str | Path,
    output_dir: Path,
    options: ConversionOptions | None = None,
    metadata_override: SongMetadata | None = None,
) -> ConversionResult:
    """Convert sheet music, audio, video, or a URL into a full piano cover bundle."""
    opts = options or ConversionOptions()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_type = detect_input_type(source)
    warnings: list[str] = []

    if input_type == InputType.SPOTIFY:
        raise RuntimeError(
            "Spotify URIs cannot be downloaded directly (DRM). Play the track in Spotify "
            "and run `piano-cover listen --spotify` to capture it cleanly via PipeWire."
        )

    with tempfile.TemporaryDirectory(prefix="piano_cover_") as tmp_str:
        work_dir = Path(tmp_str)
        raw_title = (
            metadata_override.title
            if metadata_override and metadata_override.title
            else Path(str(source)).stem.replace("_", " ").title()
        )
        meta = metadata_override or SongMetadata(title=raw_title, source=str(source))
        stem = _slugify(meta.title if metadata_override else Path(str(source)).stem)

        arrangement: PianoArrangement
        engine_used: str
        precomputed_midi: Path | None = None

        if input_type == InputType.SHEET_SYMBOLIC:
            arrangement, engine_used = _arrange_from_symbolic(Path(source), opts)
            if metadata_override:
                arrangement = arrangement.model_copy(update={"metadata": metadata_override})

        elif input_type == InputType.SHEET_IMAGE:
            omr_xml = run_omr(Path(source), work_dir / "omr", backend=opts.omr_backend)
            arrangement, inner_engine = _arrange_from_symbolic(omr_xml, opts)
            engine_used = f"omr->{inner_engine}"

        else:
            # AUDIO, VIDEO, or URL
            if input_type == InputType.URL:
                dl_path, url_title = download_url_audio(str(source), work_dir / "download")
                if not metadata_override:
                    meta = SongMetadata(title=url_title, source=str(source))
                    stem = _slugify(url_title)
                media_path = dl_path
            else:
                media_path = Path(source)

            wav_in = extract_audio(
                media_path, work_dir / "input.wav", sample_rate=44100, mono=False
            )

            if opts.engine == AudioEngine.POP2PIANO:
                raw_mid = work_dir / "pop2piano_raw.mid"
                generate_pop2piano_midi(wav_in, raw_mid, composer=opts.composer, device=opts.device)
                precomputed_midi = raw_mid
                arrangement, _ = _arrange_from_symbolic(raw_mid, opts)
                arrangement = arrangement.model_copy(update={"metadata": meta})
                engine_used = f"pop2piano ({opts.composer})"

            elif opts.engine == AudioEngine.TRANSKUN:
                raw_mid = work_dir / "transkun_raw.mid"
                transcribe_solo_piano_transkun(wav_in, raw_mid, device=opts.device)
                precomputed_midi = raw_mid
                arrangement, _ = _arrange_from_symbolic(raw_mid, opts)
                arrangement = arrangement.model_copy(update={"metadata": meta})
                engine_used = "transkun"

            else:
                arrangement = audio_to_piano_arrangement(
                    wav_in, options=opts, metadata=meta, work_dir=work_dir
                )
                engine_used = f"hybrid ({opts.style.value}/{opts.difficulty.value})"

        # 1. Write MIDI
        midi_path = output_dir / f"{stem}.mid"
        if precomputed_midi is not None and opts.transpose == 0:
            midi_path.write_bytes(precomputed_midi.read_bytes())
        else:
            write_midi(arrangement, midi_path)

        # 2. Render WAV / optional MP3
        wav_path: Path | None = None
        mp3_path: Path | None = None
        if opts.render_audio or opts.render_mp3 or opts.render_video:
            wav_path = output_dir / f"{stem}.wav"
            render_midi_to_wav(
                midi_path,
                wav_path,
                soundfont_path=opts.soundfont_path,
                sample_rate=opts.sample_rate,
                backend=opts.audio_backend,
            )
        if opts.render_mp3 and wav_path is not None:
            mp3_path = encode_audio(wav_path, output_dir / f"{stem}.mp3")

        # 3. Render sheet music (MusicXML / SVG / PDF)
        musicxml_path: Path | None = None
        svg_paths: list[Path] = []
        pdf_path: Path | None = None
        if opts.render_sheet:
            try:
                musicxml_path, svg_paths, pdf_path = render_sheet_music(
                    arrangement,
                    output_dir=output_dir,
                    stem=stem,
                    render_svg=opts.render_svg,
                    render_pdf=opts.render_pdf,
                )
            except Exception as exc:
                warnings.append(f"Sheet music rendering warning: {exc}")

        # 4. Optional falling-notes MP4 video
        video_path: Path | None = None
        if opts.render_video and wav_path is not None:
            video_path = render_pianoroll_video(arrangement, wav_path, output_dir / f"{stem}.mp4")

    return ConversionResult(
        input_source=str(source),
        input_type=input_type,
        output_dir=output_dir,
        title=arrangement.metadata.title,
        engine_used=engine_used,
        tempo_bpm=round(arrangement.tempo_bpm, 1),
        key_signature=arrangement.key_signature,
        time_signature=arrangement.time_signature,
        rh_note_count=len(arrangement.rh_notes),
        lh_note_count=len(arrangement.lh_notes),
        midi_path=midi_path,
        wav_path=wav_path,
        mp3_path=mp3_path,
        musicxml_path=musicxml_path,
        svg_paths=svg_paths,
        pdf_path=pdf_path,
        video_path=video_path,
        warnings=warnings,
    )
