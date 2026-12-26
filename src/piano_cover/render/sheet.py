"""Grand Staff MusicXML generation (`music21`), SVG engraving (`verovio`), and PDF export."""

from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path

from piano_cover.arrange.hands import group_onset_clusters
from piano_cover.models import NoteEvent, PianoArrangement


def _quantize_quarter(value: float, step: float = 0.25) -> float:
    return round(value / step) * step


def _ceil_to_grid(value: float, step: float) -> float:
    if step <= 0:
        return max(0.0, value)
    return math.ceil((max(0.0, value) - 1e-9) / step) * step


def _pad_part_to_quarter(part, target_q: float, meas_q: float, min_quarter: float = 0.25) -> None:
    """Pad a flat `music21.stream.Part` up to `target_q` with bar-aligned expressible rests."""
    from music21 import note as m21_note

    cur = _quantize_quarter(float(part.highestTime), min_quarter)
    end = _quantize_quarter(target_q, min_quarter)
    if end <= cur + 1e-6:
        return

    bars_done = math.floor((cur + 1e-9) / meas_q)
    next_bar = (bars_done + 1) * meas_q
    rem_in_bar = _quantize_quarter(next_bar - cur, min_quarter)
    if 0.0 < rem_in_bar < meas_q - 1e-6:
        step = _quantize_quarter(min(rem_in_bar, end - cur), min_quarter)
        if step >= min_quarter - 1e-6:
            part.insert(cur, m21_note.Rest(quarterLength=step))
            cur = _quantize_quarter(cur + step, min_quarter)

    while cur < end - 1e-6:
        step = _quantize_quarter(min(meas_q, end - cur), min_quarter)
        if step < min_quarter - 1e-6:
            break
        part.insert(cur, m21_note.Rest(quarterLength=step))
        cur = _quantize_quarter(cur + step, min_quarter)


def _populate_voice_notes(
    container,
    notes: list[NoteEvent],
    tempo_bpm: float,
    min_quarter: float = 0.25,
    stem_direction: str | None = None,
    bar_quarter: float = 4.0,
) -> None:
    from music21 import chord as m21_chord
    from music21 import duration as m21_duration
    from music21 import note as m21_note

    if not notes:
        container.append(m21_note.Rest(quarterLength=bar_quarter))
        return

    q_per_sec = max(20.0, tempo_bpm) / 60.0
    clusters = group_onset_clusters(notes, tolerance_sec=0.03)
    quantized: list[tuple[float, float, list[int]]] = []
    for cluster in clusters:
        q_start = max(0.0, _quantize_quarter(cluster[0].start * q_per_sec, min_quarter))
        raw_dur = max(n.duration for n in cluster) * q_per_sec
        q_dur = min(max(min_quarter, _quantize_quarter(raw_dur, min_quarter)), 16.0)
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
    bar_quarter: float = 4.0,
) -> None:
    from music21 import note as m21_note

    if not notes:
        part.append(m21_note.Rest(quarterLength=bar_quarter))
        return

    _populate_voice_notes(part, notes, tempo_bpm, min_quarter, bar_quarter=bar_quarter)


def _pad_part_measures(part, target_measures: int, meas_q: float) -> None:
    """Append full-measure rests so RH and LH staves always have identical measure counts."""
    from music21 import note as m21_note
    from music21 import stream as m21_stream

    cur = len(list(part.getElementsByClass(m21_stream.Measure)))
    for m_num in range(cur + 1, target_measures + 1):
        pad_m = m21_stream.Measure(number=m_num)
        pad_m.append(m21_note.Rest(quarterLength=meas_q))
        part.append(pad_m)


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

    ts_obj = m21_meter.TimeSignature(ts_str)
    meas_q = float(ts_obj.barDuration.quarterLength)

    p1 = m21_stream.Part()
    p2 = m21_stream.Part()
    p1.insert(0.0, m21_meter.TimeSignature(ts_str))
    p2.insert(0.0, m21_meter.TimeSignature(ts_str))
    _populate_voice_notes(
        p1, vocal_notes, tempo_bpm, min_quarter, stem_direction="up", bar_quarter=meas_q
    )
    _populate_voice_notes(
        p2, other_notes, tempo_bpm, min_quarter, stem_direction="down", bar_quarter=meas_q
    )
    aligned_max_q = max(
        _ceil_to_grid(max(max_q, float(p1.highestTime), float(p2.highestTime), meas_q), meas_q),
        meas_q,
    )
    for p_tmp in (p1, p2):
        _pad_part_to_quarter(p_tmp, aligned_max_q, meas_q, min_quarter=min_quarter)
        p_tmp.makeMeasures(inPlace=True)
        p_tmp.makeTies(inPlace=True)

    m1s = list(p1.getElementsByClass(m21_stream.Measure))
    m2s = list(p2.getElementsByClass(m21_stream.Measure))
    n_measures = max(len(m1s), len(m2s), 1)
    measures: list = []
    for idx in range(n_measures):
        meas = m21_stream.Measure(number=idx + 1)
        if idx == 0:
            for el in header_elements:
                meas.insert(0.0, el)
        v1 = m21_stream.Voice(id="1")
        v2 = m21_stream.Voice(id="2")
        v1_els = list(m1s[idx].notesAndRests) if idx < len(m1s) else []
        v2_els = list(m2s[idx].notesAndRests) if idx < len(m2s) else []
        if v1_els:
            for el in v1_els:
                v1.insert(float(el.offset), el)
        else:
            v1.insert(0.0, m21_note.Rest(quarterLength=meas_q))
        if v2_els:
            for el in v2_els:
                v2.insert(float(el.offset), el)
        else:
            v2.insert(0.0, m21_note.Rest(quarterLength=meas_q))
        meas.insert(0.0, v1)
        meas.insert(0.0, v2)
        measures.append(meas)
    return measures


def arrangement_to_music21_score(arrangement: PianoArrangement):
    """Build a 2-staff Grand Staff `music21.stream.Score` from a `PianoArrangement`."""
    from music21 import clef, instrument, key, layout, metadata, meter, stream, tempo

    score = stream.Score()
    md = metadata.Metadata()
    md.title = arrangement.metadata.title
    md.composer = arrangement.metadata.artist
    score.metadata = md

    raw_ts = (arrangement.time_signature or "4/4").strip()
    try:
        ts_obj = meter.TimeSignature(raw_ts)
        ts_str = raw_ts
    except Exception:
        ts_str = "4/4"
        ts_obj = meter.TimeSignature(ts_str)
    meas_q = max(0.5, float(ts_obj.barDuration.quarterLength))

    ks_str = (arrangement.key_signature or "C").strip()
    is_minor = ks_str.lower().endswith("minor") or (
        ks_str.endswith("m") and not ks_str.lower().endswith("maj")
    )
    if ks_str.lower().endswith(("minor", "major")):
        tonic = ks_str[:-5].strip()
    elif is_minor:
        tonic = ks_str[:-1].strip()
    else:
        tonic = ks_str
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

    min_q = 0.25 if abs(meas_q / 0.25 - round(meas_q / 0.25)) < 1e-6 else 0.125

    lh_part.insert(0.0, instrument.Piano())
    lh_part.insert(0.0, clef.BassClef())
    lh_part.insert(0.0, meter.TimeSignature(ts_str))
    lh_part.insert(0.0, key.Key(ks_obj.tonic.name, ks_obj.mode))
    _populate_hand_part(
        lh_part, arrangement.lh_notes, arrangement.tempo_bpm, min_quarter=min_q, bar_quarter=meas_q
    )

    if use_two_voice_rh:
        # Estimate combined duration across both RH voices and LH before building measures.
        q_per_sec = max(20.0, arrangement.tempo_bpm) / 60.0
        rh_max_q = max(
            (_quantize_quarter(n.end * q_per_sec, min_q) for n in arrangement.rh_notes),
            default=0.0,
        )
        target_q = max(
            _ceil_to_grid(max(rh_max_q, float(lh_part.highestTime), meas_q), meas_q),
            meas_q,
        )
        _pad_part_to_quarter(lh_part, target_q, meas_q, min_quarter=min_q)
        lh_part.makeMeasures(inPlace=True)
        lh_part.makeTies(inPlace=True)
        n_lh_meas = len(list(lh_part.getElementsByClass(stream.Measure)))
        # Match measure ceiling cleanly using whole measures.
        rh_header = [
            instrument.Piano(),
            clef.TrebleClef(),
            meter.TimeSignature(ts_str),
            key.Key(ks_obj.tonic.name, ks_obj.mode),
            tempo.MetronomeMark(number=round(float(arrangement.tempo_bpm), 1)),
        ]
        rh_target_q = max(target_q, n_lh_meas * meas_q)
        rh_measures = _build_two_voice_measures(
            rh_vocal,
            rh_other,
            arrangement.tempo_bpm,
            ts_str,
            ks_obj,
            rh_target_q,
            rh_header,
            min_quarter=min_q,
        )
        for meas in rh_measures:
            rh_part.append(meas)
        n_rh_meas = len(rh_measures)
        if n_lh_meas < n_rh_meas:
            _pad_part_measures(lh_part, n_rh_meas, meas_q)
        elif n_rh_meas < n_lh_meas:
            _pad_part_measures(rh_part, n_lh_meas, meas_q)
    else:
        rh_part.insert(0.0, instrument.Piano())
        rh_part.insert(0.0, clef.TrebleClef())
        rh_part.insert(0.0, meter.TimeSignature(ts_str))
        rh_part.insert(0.0, key.Key(ks_obj.tonic.name, ks_obj.mode))
        rh_part.insert(0.0, tempo.MetronomeMark(number=round(float(arrangement.tempo_bpm), 1)))
        _populate_hand_part(
            rh_part,
            arrangement.rh_notes,
            arrangement.tempo_bpm,
            min_quarter=min_q,
            bar_quarter=meas_q,
        )
        target_q = max(
            _ceil_to_grid(
                max(float(rh_part.highestTime), float(lh_part.highestTime), meas_q), meas_q
            ),
            meas_q,
        )
        for part in (rh_part, lh_part):
            _pad_part_to_quarter(part, target_q, meas_q, min_quarter=min_q)
        rh_part.makeMeasures(inPlace=True)
        lh_part.makeMeasures(inPlace=True)
        rh_part.makeTies(inPlace=True)
        lh_part.makeTies(inPlace=True)
        n_rh_meas = len(list(rh_part.getElementsByClass(stream.Measure)))
        n_lh_meas = len(list(lh_part.getElementsByClass(stream.Measure)))
        if n_rh_meas != n_lh_meas:
            target_m = max(n_rh_meas, n_lh_meas)
            _pad_part_measures(rh_part, target_m, meas_q)
            _pad_part_measures(lh_part, target_m, meas_q)

    score.insert(0.0, rh_part)
    score.insert(0.0, lh_part)
    score.insert(
        0.0,
        layout.StaffGroup([rh_part, lh_part], name="Piano", abbreviation="Pno.", symbol="brace"),
    )

    from music21 import duration as m21_duration

    for el in score.recurse().notesAndRests:
        if el.duration.type == "inexpressible":
            snapped = max(min_q, _quantize_quarter(float(el.quarterLength), min_q))
            el.duration = m21_duration.Duration(min(snapped, 16.0))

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
