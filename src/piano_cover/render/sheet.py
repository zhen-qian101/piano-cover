"""Grand Staff MusicXML generation (`music21`), SVG engraving (`verovio`), and PDF export."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from piano_cover.arrange.hands import group_onset_clusters
from piano_cover.models import NoteEvent, PianoArrangement


def _quantize_quarter(value: float, step: float = 0.25) -> float:
    return round(value / step) * step


def _populate_hand_part(
    part,
    notes: list[NoteEvent],
    tempo_bpm: float,
    min_quarter: float = 0.25,
) -> None:
    from music21 import chord as m21_chord
    from music21 import duration as m21_duration
    from music21 import note as m21_note

    if not notes:
        part.append(m21_note.Rest(quarterLength=4.0))
        return

    q_per_sec = max(20.0, tempo_bpm) / 60.0
    clusters = group_onset_clusters(notes, tolerance_sec=0.03)
    # Build quantized onset slots so simultaneous chords stay intact without overlapping voices.
    quantized: list[tuple[float, float, list[int]]] = []
    for cluster in clusters:
        q_start = max(0.0, _quantize_quarter(cluster[0].start * q_per_sec, min_quarter))
        raw_dur = max(n.duration for n in cluster) * q_per_sec
        q_dur = max(min_quarter, _quantize_quarter(raw_dur, min_quarter))
        pitches = sorted({int(n.pitch) for n in cluster})
        if quantized and abs(quantized[-1][0] - q_start) < 1e-6:
            prev_s, prev_d, prev_p = quantized[-1]
            quantized[-1] = (prev_s, max(prev_d, q_dur), sorted({*prev_p, *pitches}))
        else:
            quantized.append((q_start, q_dur, pitches))

    for idx, (q_start, q_dur, pitches) in enumerate(quantized):
        if idx + 1 < len(quantized):
            next_start = quantized[idx + 1][0]
            max_dur = next_start - q_start
            if max_dur >= min_quarter:
                q_dur = min(q_dur, max_dur)
        dur = m21_duration.Duration(q_dur)
        elem = (
            m21_note.Note(pitches[0], duration=dur)
            if len(pitches) == 1
            else m21_chord.Chord(pitches, duration=dur)
        )
        part.insert(q_start, elem)


def arrangement_to_music21_score(arrangement: PianoArrangement):
    """Build a 2-staff Grand Staff `music21.stream.Score` from a `PianoArrangement`."""
    from music21 import clef, instrument, key, layout, metadata, meter, stream, tempo

    score = stream.Score()
    md = metadata.Metadata()
    md.title = arrangement.metadata.title
    md.composer = arrangement.metadata.artist
    score.metadata = md

    rh_part = stream.Part(id="RH")
    rh_part.partName = "Piano"
    rh_part.insert(0.0, instrument.Piano())
    rh_part.insert(0.0, clef.TrebleClef())

    lh_part = stream.Part(id="LH")
    lh_part.partName = ""
    lh_part.insert(0.0, instrument.Piano())
    lh_part.insert(0.0, clef.BassClef())

    # Tempo, meter, key on both staves for clean MusicXML round-tripping.
    ts_str = arrangement.time_signature or "4/4"
    ks_str = (arrangement.key_signature or "C").strip()
    is_minor = ks_str.endswith("m") and not ks_str.lower().endswith("maj")
    tonic = ks_str[:-1] if is_minor else ks_str

    for part in (rh_part, lh_part):
        part.insert(0.0, meter.TimeSignature(ts_str))
        try:
            part.insert(0.0, key.Key(tonic, "minor" if is_minor else "major"))
        except Exception:
            part.insert(0.0, key.Key("C"))
    rh_part.insert(0.0, tempo.MetronomeMark(number=round(float(arrangement.tempo_bpm), 1)))

    _populate_hand_part(rh_part, arrangement.rh_notes, arrangement.tempo_bpm)
    _populate_hand_part(lh_part, arrangement.lh_notes, arrangement.tempo_bpm)

    # Pad shorter staff so both staves share the same measure count.
    max_q = max(float(rh_part.highestTime), float(lh_part.highestTime), 4.0)
    from music21 import note as m21_note

    for part in (rh_part, lh_part):
        if float(part.highestTime) < max_q - 1e-6:
            part.insert(
                float(part.highestTime),
                m21_note.Rest(quarterLength=max_q - float(part.highestTime)),
            )

    rh_part.makeMeasures(inPlace=True)
    lh_part.makeMeasures(inPlace=True)
    rh_part.makeTies(inPlace=True)
    lh_part.makeTies(inPlace=True)

    score.insert(0.0, rh_part)
    score.insert(0.0, lh_part)
    score.insert(
        0.0,
        layout.StaffGroup([rh_part, lh_part], name="Piano", abbreviation="Pno.", symbol="brace"),
    )
    return score


def render_sheet_music(
    arrangement: PianoArrangement,
    output_dir: Path,
    stem: str,
    render_svg: bool = True,
    render_pdf: bool = True,
) -> tuple[Path, list[Path], Path | None]:
    """Export Grand Staff MusicXML, Verovio SVGs, and merged multi-page PDF."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    score = arrangement_to_music21_score(arrangement)
    musicxml_path = output_dir / f"{stem}.musicxml"
    score.write("musicxml", fp=str(musicxml_path))

    svg_paths: list[Path] = []
    pdf_path: Path | None = None

    if render_svg or render_pdf:
        import verovio

        tk = verovio.toolkit()
        tk.setOptions(
            {
                "pageWidth": 2100,
                "pageHeight": 2970,
                "scale": 40,
                "adjustPageHeight": False,
                "header": "auto",
                "footer": "none",
            }
        )
        loaded = tk.loadFile(str(musicxml_path))
        if not loaded:
            raise RuntimeError(f"Verovio failed to load generated MusicXML: {musicxml_path}")

        page_count = int(tk.getPageCount())
        svg_strings: list[str] = []
        for page_num in range(1, page_count + 1):
            svg_text = tk.renderToSVG(page_num)
            svg_strings.append(svg_text)
            if render_svg:
                svg_out = output_dir / f"{stem}_page_{page_num}.svg"
                svg_out.write_text(svg_text, encoding="utf-8")
                svg_paths.append(svg_out)

        if render_pdf and svg_strings:
            import cairosvg
            from pypdf import PdfReader, PdfWriter

            writer = PdfWriter()
            for svg_text in svg_strings:
                pdf_bytes = cairosvg.svg2pdf(bytestring=svg_text.encode("utf-8"))
                reader = PdfReader(BytesIO(pdf_bytes))
                for page in reader.pages:
                    writer.add_page(page)

            pdf_path = output_dir / f"{stem}.pdf"
            with pdf_path.open("wb") as fh:
                writer.write(fh)

    return musicxml_path, svg_paths, pdf_path
