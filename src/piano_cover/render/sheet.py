"""Grand Staff MusicXML generation (`music21`), SVG engraving (`verovio`), and PDF export."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from piano_cover.arrange.hands import group_onset_clusters
from piano_cover.models import NoteEvent, PianoArrangement


def _quantize_quarter(value: float, step: float = 0.25) -> float:
    return round(value / step) * step


def _populate_voice_notes(
    container,
    notes: list[NoteEvent],
    tempo_bpm: float,
    min_quarter: float = 0.25,
    stem_direction: str | None = None,
) -> None:
    from music21 import chord as m21_chord
    from music21 import duration as m21_duration
    from music21 import note as m21_note

    if not notes:
        container.append(m21_note.Rest(quarterLength=4.0))
        return

    q_per_sec = max(20.0, tempo_bpm) / 60.0
    clusters = group_onset_clusters(notes, tolerance_sec=0.03)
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
        if stem_direction:
            elem.stemDirection = stem_direction
        container.insert(q_start, elem)


def _populate_hand_part(
    part,
    notes: list[NoteEvent],
    tempo_bpm: float,
    min_quarter: float = 0.25,
) -> None:
    from music21 import note as m21_note
    from music21 import stream as m21_stream

    if not notes:
        part.append(m21_note.Rest(quarterLength=4.0))
        return

    vocal_notes = [n for n in notes if n.voice == "vocal_lead"]
    other_notes = [n for n in notes if n.voice != "vocal_lead"]
    if vocal_notes and other_notes:
        v1 = m21_stream.Voice(id="1")
        v2 = m21_stream.Voice(id="2")
        _populate_voice_notes(v1, vocal_notes, tempo_bpm, min_quarter, stem_direction="up")
        _populate_voice_notes(v2, other_notes, tempo_bpm, min_quarter, stem_direction="down")
        part.insert(0.0, v1)
        part.insert(0.0, v2)
        return

    _populate_voice_notes(part, notes, tempo_bpm, min_quarter)


def _build_two_voice_measures(
    vocal_notes: list[NoteEvent],
    other_notes: list[NoteEvent],
    tempo_bpm: float,
    ts_str: str,
    ks_obj,
    max_q: float,
    header_elements: list,
    min_quarter: float = 0.25,
) -> list:
    from music21 import meter as m21_meter
    from music21 import note as m21_note
    from music21 import stream as m21_stream

    p1 = m21_stream.Part()
    p2 = m21_stream.Part()
    p1.insert(0.0, m21_meter.TimeSignature(ts_str))
    p2.insert(0.0, m21_meter.TimeSignature(ts_str))
    _populate_voice_notes(p1, vocal_notes, tempo_bpm, min_quarter, stem_direction="up")
    _populate_voice_notes(p2, other_notes, tempo_bpm, min_quarter, stem_direction="down")
    for p_tmp in (p1, p2):
        if float(p_tmp.highestTime) < max_q - 1e-6:
            p_tmp.insert(
                float(p_tmp.highestTime),
                m21_note.Rest(quarterLength=max_q - float(p_tmp.highestTime)),
            )
        p_tmp.makeMeasures(inPlace=True)
        p_tmp.makeTies(inPlace=True)

    m1s = list(p1.getElementsByClass(m21_stream.Measure))
    m2s = list(p2.getElementsByClass(m21_stream.Measure))
    n_measures = max(len(m1s), len(m2s))
    measures: list = []
    for idx in range(n_measures):
        meas = m21_stream.Measure(number=idx + 1)
        if idx == 0:
            for el in header_elements:
                meas.insert(0.0, el)
        v1 = m21_stream.Voice(id="1")
        v2 = m21_stream.Voice(id="2")
        if idx < len(m1s):
            for el in list(m1s[idx].notesAndRests):
                v1.insert(float(el.offset), el)
        if idx < len(m2s):
            for el in list(m2s[idx].notesAndRests):
                v2.insert(float(el.offset), el)
        meas.insert(0.0, v1)
        meas.insert(0.0, v2)
        measures.append(meas)
    return measures


def arrangement_to_music21_score(arrangement: PianoArrangement):
    """Build a 2-staff Grand Staff `music21.stream.Score` from a `PianoArrangement`."""
    from music21 import clef, instrument, key, layout, metadata, meter, stream, tempo
    from music21 import note as m21_note

    score = stream.Score()
    md = metadata.Metadata()
    md.title = arrangement.metadata.title
    md.composer = arrangement.metadata.artist
    score.metadata = md

    ts_str = arrangement.time_signature or "4/4"
    ks_str = (arrangement.key_signature or "C").strip()
    is_minor = ks_str.endswith("m") and not ks_str.lower().endswith("maj")
    tonic = ks_str[:-1] if is_minor else ks_str
    try:
        ks_obj = key.Key(tonic, "minor" if is_minor else "major")
    except Exception:
        ks_obj = key.Key("C")

    rh_vocal = [n for n in arrangement.rh_notes if n.voice == "vocal_lead"]
    rh_other = [n for n in arrangement.rh_notes if n.voice != "vocal_lead"]
    use_two_voice_rh = bool(rh_vocal and rh_other)

    rh_part = stream.Part(id="RH")
    rh_part.partName = "Piano"
    lh_part = stream.Part(id="LH")
    lh_part.partName = ""

    lh_part.insert(0.0, instrument.Piano())
    lh_part.insert(0.0, clef.BassClef())
    lh_part.insert(0.0, meter.TimeSignature(ts_str))
    lh_part.insert(0.0, key.Key(ks_obj.tonic.name, ks_obj.mode))
    _populate_hand_part(lh_part, arrangement.lh_notes, arrangement.tempo_bpm)

    if use_two_voice_rh:
        # Estimate combined duration across both RH voices and LH before building measures.
        q_per_sec = max(20.0, arrangement.tempo_bpm) / 60.0
        rh_max_q = max((n.end * q_per_sec for n in arrangement.rh_notes), default=0.0)
        max_q = max(rh_max_q, float(lh_part.highestTime), 4.0)
        if float(lh_part.highestTime) < max_q - 1e-6:
            lh_part.insert(
                float(lh_part.highestTime),
                m21_note.Rest(quarterLength=max_q - float(lh_part.highestTime)),
            )
        lh_part.makeMeasures(inPlace=True)
        lh_part.makeTies(inPlace=True)
        n_lh_meas = len(list(lh_part.getElementsByClass(stream.Measure)))
        # Match measure ceiling cleanly using whole measures.
        ts_obj = meter.TimeSignature(ts_str)
        meas_q = float(ts_obj.barDuration.quarterLength)
        rh_header = [
            instrument.Piano(),
            clef.TrebleClef(),
            meter.TimeSignature(ts_str),
            key.Key(ks_obj.tonic.name, ks_obj.mode),
            tempo.MetronomeMark(number=round(float(arrangement.tempo_bpm), 1)),
        ]
        target_q = max(max_q, n_lh_meas * meas_q)
        rh_measures = _build_two_voice_measures(
            rh_vocal, rh_other, arrangement.tempo_bpm, ts_str, ks_obj, target_q, rh_header
        )
        for meas in rh_measures:
            rh_part.append(meas)
        n_rh_meas = len(rh_measures)
        if n_lh_meas < n_rh_meas:
            for m_num in range(n_lh_meas + 1, n_rh_meas + 1):
                pad_m = stream.Measure(number=m_num)
                pad_m.append(m21_note.Rest(quarterLength=meas_q))
                lh_part.append(pad_m)
    else:
        rh_part.insert(0.0, instrument.Piano())
        rh_part.insert(0.0, clef.TrebleClef())
        rh_part.insert(0.0, meter.TimeSignature(ts_str))
        rh_part.insert(0.0, key.Key(ks_obj.tonic.name, ks_obj.mode))
        rh_part.insert(0.0, tempo.MetronomeMark(number=round(float(arrangement.tempo_bpm), 1)))
        _populate_hand_part(rh_part, arrangement.rh_notes, arrangement.tempo_bpm)
        max_q = max(float(rh_part.highestTime), float(lh_part.highestTime), 4.0)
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
