#!/usr/bin/env python3
"""Generalized end-to-end fulfillment pipeline for piano-cover song requests.

Phase 1 — Sheet-music-first lookup (unless `--from-audio`):
  - Uses `--sheet <local_path_or_url>` if supplied, or a direct symbolic `source_url`,
    or a legal unauthenticated Mutopia Project public-domain catalog search.
  - Parses via `piano_cover.ingest.score.load_symbolic_score`, arranges via `PianoArranger`,
    lifts the soprano melody (`vel 102–124`) above muted accompaniment (`vel 40–68`,
    bass `<= 74`), and renders separate-stem grand-piano audio, dusk MP4 (`VOCAL`/`ACCOMP`
    ribbons), `poster.png`, `.mid`, `.musicxml`, Verovio SVGs, and `.pdf`.
  - Sets `source_kind="sheet_music"`.

Phase 2 — Vocal-forward audio-to-piano cover (when no sheet music found or `--from-audio`):
  - Fetches audio with unauthenticated `yt-dlp` (zero anti-bot/CAPTCHA bypass!).
  - If request notes explicitly ask for solo-piano transcription, runs `transkun` v2.
  - Otherwise runs the generalized RTX 5090 pipeline for ANY key and tempo:
      1. `demucs` (`htdemucs_6s`, fallback `htdemucs`) stem separation
      2. `beat_this` neural beats/downbeats (fallback `librosa`) + meter detection
      3. Krumhansl-Schmuckler major/minor key detection
      4. `torchfcpe` clean vocal F0 (RMS gate, STFT octave fix, median syllables, legato)
      5. `sweetcocoa/pop2piano` via `EssentiaFreePop2PianoExtractor` (multi-composer
         benchmark selecting top key + chroma + bass alignment)
      6. Strict vocal-forward masking window (`>= 98%` unmasked clearance), rest-only harp
         turnaround fills, climax lower-octave doubling (`max_span=12`), CC64 pedaling
      7. Separate-stem `symusic==0.5.9` `MuseScoreGeneral` SF3 synthesis (`+6.5 dB`
         active-vocal RMS prominence, true-peak `<= -2.0 dBTP` WAV / `<= -1.0 dBTP` MP3/AAC)
      8. Minimalist dusk `1280x720` 30 fps H.264/AAC `+faststart` MP4 (`< 12 MiB`) with
         champagne-gold `VOCAL` ribbons over slate `ACCOMP` ribbons + full score bundle.
  - Sets `source_kind="audio_vocal_cover"`.

Phase 3 — Cloudflare R2 + D1 publishing (skipped on `--dry-run`):
  - Updates D1 request status at every phase (`searching_sheet` -> `converting` ->
    `uploading` -> `completed` or `failed`) and uploads the full 19-key Track bundle.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import median_filter
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cloudflare_api as cf_api  # noqa: E402

from piano_cover.arrange.arranger import PianoArranger  # noqa: E402
from piano_cover.arrange.composer import _dedupe_same_pitch_overlaps  # noqa: E402
from piano_cover.arrange.hands import (  # noqa: E402
    enforce_hand_span,
    group_onset_clusters,
    split_hands,
)
from piano_cover.audio.chords import estimate_chords  # noqa: E402
from piano_cover.audio.transcribe import transcribe_solo_piano_transkun  # noqa: E402
from piano_cover.ingest.media import resolve_ffmpeg  # noqa: E402
from piano_cover.ingest.score import load_symbolic_score  # noqa: E402
from piano_cover.models import (  # noqa: E402
    ArrangementStyle,
    ChordEvent,
    ConversionOptions,
    Difficulty,
    NoteEvent,
    PedalEvent,
    PianoArrangement,
    SongMetadata,
    clamp_piano_pitch,
)
from piano_cover.render.audio import encode_audio, find_default_sfz, render_midi_to_wav  # noqa: E402
from piano_cover.render.midi import write_midi  # noqa: E402
from piano_cover.render.sheet import render_sheet_music  # noqa: E402

ANALYSIS_SAMPLE_RATE = 44100
SAMPLE_RATE = 48000
MP3_BITRATE = "256k"
DEFAULT_VIDEO_PRESET = "aurora-embers"
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 30
MARGIN_X = 64
CONTENT_W = VIDEO_WIDTH - 2 * MARGIN_X
HEADER_BOTTOM = 104
STAGE_TOP = 112
ROLL_BOTTOM = 562
KB_HEIGHT = 100
KB_BOTTOM = ROLL_BOTTOM + KB_HEIGHT
LOOKAHEAD_SEC = 3.1
POSTER_FRACTION = 0.62

TARGET_VOCAL_LEAD_DB_AUDIO = 6.5
TARGET_VOCAL_LEAD_DB_SHEET = 6.0
MASTER_WAV_CEILING_DB = -2.0
MAX_DECODED_TP_DB = -1.0
MAX_MP4_BYTES = 11.5 * 1024 * 1024  # keep strictly < 12 MiB
MAX_SHEET_BYTES = 20 * 1024 * 1024

SYMBOLIC_SHEET_EXTS = frozenset({".musicxml", ".mxl", ".xml", ".mid", ".midi", ".abc", ".krn"})
OMR_SHEET_EXTS = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp"})
ALLOWED_SHEET_EXTS = SYMBOLIC_SHEET_EXTS | OMR_SHEET_EXTS

_CJK_TRAD_SRC = (
    "鋼譜華鴉煙夢風愛聽說開門獨彈樂純現場鬥蒼塵裡題視頻學編聲響時間長無與為這"
    "個們來點對過還讓從進發後氣書畫語話頭淚藍紅綠黃雲葉樹鳥魚龍鳳劍戰國邊遠難輕"
    "強萬雙隻節調鍵盤錄號組總結終絕斷續飛躍墜歸離見親問認識記憶歲舊轉輪迴變滅燒"
    "燈燭鏡傷嘆願歡驚懼靜翻奏"
    "倫傑陽專輯詞質陳張劉楊趙許孫鄭謝韓馮蕭鄧臺灣粵漢戀兒體單動遊戲劇電損簡線藝術會飯"
)
_CJK_SIMP_DST = (
    "钢谱华鸦烟梦风爱听说开门独弹乐纯现场斗苍尘里题视频学编声响时间长无与为这"
    "个们来点对过还让从进发后气书画语话头泪蓝红绿黄云叶树鸟鱼龙凤剑战国边远难轻"
    "强万双只节调键盘录号组总结终绝断续飞跃坠归离见亲问认识记忆岁旧转轮回变灭烧"
    "灯烛镜伤叹愿欢惊惧静翻奏"
    "伦杰阳专辑词质陈张刘杨赵许孙郑谢韩冯萧邓台湾粤汉恋儿体单动游戏剧电损简线艺术会饭"
)
assert len(_CJK_TRAD_SRC) == len(_CJK_SIMP_DST)
assert len(set(_CJK_TRAD_SRC)) == len(_CJK_TRAD_SRC)
_CJK_TRAD_TO_SIMP = str.maketrans(_CJK_TRAD_SRC, _CJK_SIMP_DST)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_QUERY_NOISE_TAG_MARKERS = (
    "piano",
    "sheet",
    "cover",
    "score",
    "midi",
    "musicxml",
    "pdf",
    "synthesia",
    "tutorial",
    "version",
    "ver",
    "official",
    "mv",
    "pv",
    "audio",
    "lyrics",
    "hd",
    "4k",
    "钢琴",
    "琴谱",
    "乐谱",
    "纯音乐",
    "翻奏",
    "独奏",
    "教学",
    "伴奏",
    "简谱",
    "五线谱",
    "附谱",
)
_BRACKET_TAG_RE = re.compile(r"\s*(?:\[([^\]]*)\]|\(([^)]*)\)|【([^】]*)】|（([^）]*)）)\s*")
_TRAILING_NOISE_RE = re.compile(
    r"(?:\s+(?:piano\s+sheet|piano\s+cover|piano\s+version|piano\s+solo|solo\s+piano|"
    r"sheet\s+music|synthesia|piano|sheet)|"
    r"\s*(?:钢琴版|钢琴谱|琴谱|乐谱))+$",
    re.I,
)
_BOOK_TITLE_LEFT_RE = re.compile(r"^(.+?)\s*《([^》]+)》\s*$")
_BOOK_TITLE_RIGHT_RE = re.compile(r"^\s*《([^》]+)》\s*(.+?)$")
_LATIN_THEN_CJK_RE = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9\s'’&.,!?\-]*?)\s+([\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af].*)$"
)
_CJK_THEN_LATIN_RE = re.compile(
    r"^([\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af][\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\s·•]*?)"
    r"\s+([A-Za-z0-9][A-Za-z0-9\s'’&.,!?\-]*)$"
)

_SOLO_PIANO_TITLE_MARKERS = (
    "piano cover",
    "solo piano",
    "piano solo",
    "piano version",
    "piano arrangement",
    "piano tutorial",
    "piano sheet",
    "synthesia",
    "钢琴版",
    "钢琴谱",
    "纯钢琴",
    "钢琴 piano",
    "piano -",
    "钢琴独奏",
    "钢琴翻奏",
    "钢琴演奏",
    "钢琴cover",
    "钢琴纯音乐",
    "琴谱版",
    "钢琴教学",
    "钢琴弹奏",
)
_SOLO_PIANO_HUMAN_MARKERS = (
    "piano cover",
    "solo piano",
    "钢琴翻奏",
    "钢琴独奏",
    "钢琴演奏",
    "钢琴版",
)
_SOLO_PIANO_SHEET_MARKERS = ("synthesia", "琴谱", "sheet music")
_SOLO_PIANO_MASHUP_MARKERS = ("medley", "mashup", "串烧", "合集")
_SOLO_PIANO_AVOID_MARKERS = (
    "official mv",
    "歌手",
    "纯享",
    "live",
    "concert",
    "演唱会",
    "音乐会",
    "饭拍",
    "fancam",
    "reaction",
    "karaoke",
    "backing track",
    "伴奏",
    "compilation",
    "playlist",
    "1 hour",
    "10 hours",
    "有什么特别",
    "乐评",
    "翻唱",
    "合唱",
    "duet",
    "violin",
    "guitar",
    "cello",
    "orchestra",
    "flute",
    "drums",
    "ost full",
    "bgm",
)
_SOLO_PIANO_EASY_MARKERS = ("easy", "beginner", "slow", "simple")
_FULL_BAND_PREF_KEYWORDS = ("full band", "original song", "vocal cover", "with vocals")
DEFAULT_COMPOSERS = (
    "composer1",
    "composer3",
    "composer4",
    "composer10",
    "composer13",
    "composer15",
)
USER_AGENT = "piano-cover-worker/1.0"

_BLACK_PCS = {1, 3, 6, 8, 10}
_MAJOR_PC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_MINOR_PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
_MAJOR_SCALE_INTERVALS = {0, 2, 4, 5, 7, 9, 11}
_MINOR_SCALE_INTERVALS = {0, 2, 3, 5, 7, 8, 10}
# Krumhansl-Schmuckler key-finding profiles (C tonic)
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_STOPWORDS = frozenset({"the", "a", "an", "of", "in", "on", "to", "and", "for", "by", "with"})
_SOLO_PIANO_KEYWORDS = (
    "solo piano",
    "transkun",
    "transcribe",
    "piano version",
    "piano cover transcription",
    "exact piano",
    "animenz",
)
_AVOID_TITLE_TOKENS = (
    "nightcore",
    "8d audio",
    "slowed",
    "karaoke",
    "1 hour",
    "10 hours",
    "compilation",
    "playlist",
    "synthesia",
    "tutorial",
    "lesson",
    "shorts",
    "reaction",
)
_BOT_BLOCK_MARKERS = (
    "sign in to confirm",
    "not a bot",
    "captcha",
    "recaptcha",
    "turnstile",
    "challenge",
    "private video",
    "members-only",
)


@dataclass(frozen=True)
class Palette:
    """Museum-minimalism dusk twilight palette matching `generate_wanfeng.py`."""

    bg: tuple[int, int, int]
    bg_edge: tuple[int, int, int]
    ink: tuple[int, int, int]
    muted: tuple[int, int, int]
    hairline: tuple[int, int, int]
    beat_line: tuple[int, int, int]
    bar_line: tuple[int, int, int]
    vox_fill: tuple[int, int, int]
    vox_dark: tuple[int, int, int]
    vox_edge: tuple[int, int, int]
    vox_halo: tuple[int, int, int]
    dbl_fill: tuple[int, int, int]
    dbl_dark: tuple[int, int, int]
    dbl_edge: tuple[int, int, int]
    acc_fill: tuple[int, int, int]
    acc_dark: tuple[int, int, int]
    acc_edge: tuple[int, int, int]
    white_key: tuple[int, int, int]
    white_border: tuple[int, int, int]
    black_key: tuple[int, int, int]
    active_vox_white: tuple[int, int, int]
    active_acc_white: tuple[int, int, int]
    active_vox_black: tuple[int, int, int]
    active_acc_black: tuple[int, int, int]
    wave_idle: tuple[int, int, int]
    wave_active: tuple[int, int, int]
    pedal_idle: tuple[int, int, int]
    pedal_active: tuple[int, int, int]


PALETTE_DUSK = Palette(
    bg=(18, 20, 26),
    bg_edge=(11, 13, 18),
    ink=(238, 234, 226),
    muted=(132, 138, 152),
    hairline=(46, 50, 62),
    beat_line=(27, 30, 39),
    bar_line=(39, 43, 55),
    vox_fill=(242, 226, 190),  # #F2E2BE champagne-gold
    vox_dark=(222, 201, 154),
    vox_edge=(255, 246, 227),
    vox_halo=(242, 224, 180),
    dbl_fill=(212, 194, 158),
    dbl_dark=(186, 168, 134),
    dbl_edge=(236, 220, 186),
    acc_fill=(102, 112, 133),  # #667085 slate-silver
    acc_dark=(82, 93, 115),  # #525D73 slate-indigo
    acc_edge=(138, 150, 173),
    white_key=(234, 231, 225),
    white_border=(56, 60, 72),
    black_key=(26, 29, 36),
    active_vox_white=(226, 206, 166),
    active_acc_white=(116, 128, 150),
    active_vox_black=(198, 176, 132),
    active_acc_black=(82, 93, 115),
    wave_idle=(52, 57, 70),
    wave_active=(234, 218, 184),
    pedal_idle=(34, 38, 48),
    pedal_active=(194, 180, 156),
)


@dataclass
class RequestSpec:
    """Normalized song request input."""

    request_id: str | None
    query: str
    artist: str = ""
    source_url: str = ""
    notes: str = ""
    song_title: str = ""
    sheet_only: bool = False


@dataclass
class KeyEstimate:
    """Detected tonal center and diatonic pitch-class set."""

    key_signature: str
    tonic_pc: int
    is_minor: bool
    diatonic_pcs: set[int]
    confidence: float


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _note_key(note: NoteEvent) -> tuple[int, int]:
    return (int(round(note.start * 1000.0)), note.pitch)


def _slugify_track_id(text: str, seed: str = "") -> str:
    """Produce a Worker-valid track slug matching `^[a-z0-9][a-z0-9-]{1,63}$`."""
    ascii_part = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    suffix = hashlib.sha256((seed or text).encode("utf-8")).hexdigest()[:6]
    if ascii_part:
        base = ascii_part[:54].strip("-")
        slug = f"{base}-{suffix}"
    else:
        slug = f"cover-{suffix}"
    slug = re.sub(r"-+", "-", slug).strip("-")
    if len(slug) < 2:
        slug = f"cover-{suffix}"
    return slug[:63].rstrip("-")


def _safe_update_request(req_id: str | None, dry_run: bool, **fields: Any) -> None:
    if dry_run or not req_id:
        return
    try:
        cf_api.update_request(req_id, **fields)
    except Exception as exc:
        print(f"[WARN] Could not update request {req_id} status ({fields.get('status')}): {exc}")


def _strip_query_noise(text: str) -> str:
    """Remove format/sheet/video tag noise while keeping meaningful title & artist text."""
    raw = " ".join((text or "").split())
    if not raw:
        return ""

    def _drop_tag(match: re.Match[str]) -> str:
        inner = next((g for g in match.groups() if g is not None), "")
        norm_inner = _normalize_search_text(inner)
        if any(marker in norm_inner for marker in _QUERY_NOISE_TAG_MARKERS):
            return " "
        return match.group(0)

    cleaned = " ".join(_BRACKET_TAG_RE.sub(_drop_tag, raw).split())
    trimmed = _TRAILING_NOISE_RE.sub("", cleaned).strip(" -–—|/·")
    if trimmed:
        cleaned = trimmed
    return cleaned or raw


def _split_query_title_artist(query: str, explicit_artist: str = "") -> tuple[str, str]:
    q_raw = query.strip()
    q = _strip_query_noise(q_raw)
    if explicit_artist.strip():
        return q, _strip_query_noise(explicit_artist.strip())

    book_left = _BOOK_TITLE_LEFT_RE.match(q)
    if book_left:
        artist_part, title_part = (
            _strip_query_noise(book_left.group(1)),
            _strip_query_noise(book_left.group(2)),
        )
        if title_part and artist_part:
            return title_part, artist_part
    book_right = _BOOK_TITLE_RIGHT_RE.match(q)
    if book_right:
        title_part, artist_part = (
            _strip_query_noise(book_right.group(1)),
            _strip_query_noise(book_right.group(2)),
        )
        if title_part and artist_part:
            return title_part, artist_part

    for sep in (" — ", " - ", " – ", " | ", " by ", " / "):
        if sep in q:
            left, right = q.split(sep, 1)
            left_clean = _strip_query_noise(left)
            right_clean = _strip_query_noise(right)
            if left_clean and right_clean:
                return left_clean, right_clean

    m_lc = _LATIN_THEN_CJK_RE.match(q)
    if m_lc:
        left_clean = _strip_query_noise(m_lc.group(1))
        right_clean = _strip_query_noise(m_lc.group(2))
        if left_clean and right_clean:
            return left_clean, right_clean

    m_cl = _CJK_THEN_LATIN_RE.match(q)
    if m_cl:
        left_clean = _strip_query_noise(m_cl.group(1))
        right_clean = _strip_query_noise(m_cl.group(2))
        if left_clean and right_clean:
            return left_clean, right_clean

    return q, ""


def _resolve_device(device: str) -> str:
    req = (device or "auto").lower()
    if req in ("cuda", "cpu"):
        return req
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _release_gpu_memory() -> None:
    """Reclaim CPU/CUDA memory between sequential ML models without triggering lazy torch import."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def _is_http_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _url_looks_like_sheet(url: str) -> bool:
    if not _is_http_url(url):
        return False
    path = urllib.parse.urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in ALLOWED_SHEET_EXTS)


def _detect_solo_piano_request(notes: str) -> bool:
    low = (notes or "").lower()
    return any(kw in low for kw in _SOLO_PIANO_KEYWORDS)


def _detect_full_band_request(notes: str) -> bool:
    low = (notes or "").lower()
    return any(kw in low for kw in _FULL_BAND_PREF_KEYWORDS)


def _normalize_search_text(text: str) -> str:
    return (text or "").translate(_CJK_TRAD_TO_SIMP).lower()


def _title_looks_like_solo_piano(title: str) -> bool:
    norm = _normalize_search_text(title)
    if any(m in norm for m in _SOLO_PIANO_MASHUP_MARKERS):
        return False
    return any(m in norm for m in _SOLO_PIANO_TITLE_MARKERS)


def _tokenize(text: str) -> set[str]:
    norm = _normalize_search_text(text)
    toks = {t for t in re.findall(r"[a-z0-9]+", norm) if len(t) >= 2 and t not in _STOPWORDS}
    for run in _CJK_RUN_RE.findall(norm):
        for ch in run:
            toks.add(ch)
        for i in range(len(run) - 1):
            toks.add(run[i : i + 2])
    return toks


def _compute_bilingual_artist_overlap(artist_hint: str, norm_combined: str) -> float:
    clean_artist = _strip_query_noise(artist_hint)
    norm_artist = _normalize_search_text(clean_artist)
    if not norm_artist:
        return 0.0
    cand_toks = _tokenize(norm_combined)
    cjk_runs = _CJK_RUN_RE.findall(norm_artist)
    latin_words = [
        w for w in re.findall(r"[a-z0-9]+", norm_artist) if len(w) >= 2 and w not in _STOPWORDS
    ]
    if cjk_runs and latin_words:
        cjk_toks = _tokenize(" ".join(cjk_runs))
        latin_toks = set(latin_words)
        cjk_ov = len(cjk_toks & cand_toks) / float(len(cjk_toks)) if cjk_toks else 0.0
        lat_ov = len(latin_toks & cand_toks) / float(len(latin_toks)) if latin_toks else 0.0
        return max(cjk_ov, lat_ov)
    artist_toks = _tokenize(norm_artist)
    if not artist_toks:
        return 0.0
    return len(artist_toks & cand_toks) / float(len(artist_toks))


def _match_title_and_artist(
    cand_title: str,
    cand_channel: str,
    title_hint: str,
    artist_hint: str,
) -> tuple[bool, float, float]:
    """Strictly verify title & artist match, protecting short & 1-letter English titles."""
    clean_title_hint = _strip_query_noise(title_hint)
    clean_artist_hint = _strip_query_noise(artist_hint)
    norm_title_hint = _normalize_search_text(clean_title_hint)
    norm_title = _normalize_search_text(cand_title)
    norm_combined = _normalize_search_text(f"{cand_title} {cand_channel}")

    if not norm_title_hint or not norm_title:
        return False, 0.0, 0.0

    cand_title_toks = _tokenize(norm_title)
    artist_toks = _tokenize(clean_artist_hint)
    raw_title_toks = _tokenize(norm_title_hint)
    title_toks = raw_title_toks - artist_toks if (raw_title_toks - artist_toks) else raw_title_toks

    latin_words = re.findall(r"[a-z0-9]+", norm_title_hint)
    cjk_runs = _CJK_RUN_RE.findall(norm_title_hint)

    # Protect short 1-letter words in adjacent English phrases (e.g. "I Do", "A Team").
    for i in range(len(latin_words) - 1):
        w1, w2 = latin_words[i], latin_words[i + 1]
        if len(w1) == 1 or len(w2) == 1:
            pair_re = re.compile(
                rf"(?<![a-z0-9]){re.escape(w1)}[\s'’\-]+{re.escape(w2)}(?![a-z0-9])"
            )
            if not pair_re.search(norm_title):
                return False, 0.0, 0.0

    # If the entire non-CJK title is <= 2 words (e.g. "I Do", "Unravel"), require exact phrase.
    if latin_words and not cjk_runs and len(latin_words) <= 2:
        phrase_pat = r"[\s'’\-]+".join(re.escape(w) for w in latin_words)
        phrase_re = re.compile(rf"(?<![a-z0-9]){phrase_pat}(?![a-z0-9])")
        if not phrase_re.search(norm_title):
            return False, 0.0, 0.0

    # Protect short CJK titles (2-4 chars, e.g. "晚风", "晴天", "寒鸦少年").
    for run in cjk_runs:
        if 2 <= len(run) <= 4 and run not in norm_title:
            if len(run) == 2:
                return False, 0.0, 0.0
            bigrams = [run[i : i + 2] for i in range(len(run) - 1)]
            bigram_hits = sum(1 for bg in bigrams if bg in norm_title)
            if bigram_hits / float(len(bigrams)) < 0.75:
                return False, 0.0, 0.0

    if title_toks:
        title_overlap = len(title_toks & cand_title_toks) / float(len(title_toks))
    elif latin_words:
        # Single-letter-only title fallback (e.g. "U").
        joined = r"[\s'’\-]+".join(re.escape(w) for w in latin_words)
        title_overlap = 1.0 if re.search(rf"(?<![a-z0-9]){joined}(?![a-z0-9])", norm_title) else 0.0
    else:
        title_overlap = 0.0

    if clean_artist_hint:
        if title_overlap < 0.75:
            return False, title_overlap, 0.0
    else:
        min_ov = 1.0 if len(title_toks) <= 3 else 0.85
        if title_overlap < min_ov:
            return False, title_overlap, 0.0

    artist_overlap = _compute_bilingual_artist_overlap(clean_artist_hint, norm_combined)
    no_space_len = len(re.sub(r"\s+", "", norm_title_hint))
    is_short_title = no_space_len <= 6 or (
        bool(latin_words) and not cjk_runs and len(latin_words) <= 2
    )
    if clean_artist_hint and is_short_title and artist_overlap < 0.5:
        return False, title_overlap, artist_overlap

    return True, title_overlap, artist_overlap


def _truncate_display(text: str, max_chars: int) -> str:
    s = " ".join(text.split())
    if len(s) <= max_chars:
        return s
    return s[: max(1, max_chars - 1)].rstrip() + "…"


# ---------------------------------------------------------------------------
# Phase 1: Sheet-music-first lookup & soprano-prominent arrangement
# ---------------------------------------------------------------------------


def _validate_sheet_payload(payload: bytes, ctype: str, suffix: str, url: str) -> None:
    """Validate non-empty, non-HTML sheet downloads and check format magic bytes."""
    if not payload:
        raise ValueError(f"Downloaded sheet file is empty: {url}")

    head_low = payload[:1024].decode("utf-8", errors="ignore").lower()
    is_html_resp = (
        "text/html" in (ctype or "").lower()
        or head_low.lstrip().startswith("<!doctype html")
        or "<html" in head_low
    )
    if is_html_resp:
        raise ValueError(f"URL returned HTML instead of sheet music ({suffix}): {url}")
    if suffix in (".xml", ".musicxml"):
        stripped_head = head_low.lstrip("\ufeff \t\r\n")
        if not stripped_head.startswith("<") or not any(
            tag in head_low for tag in ("<?xml", "<score-partwise", "<score-timewise", "<opus")
        ):
            raise ValueError(f"URL did not return valid MusicXML content ({suffix}): {url}")
    if suffix in (".mid", ".midi") and not payload.startswith(b"MThd"):
        raise ValueError(f"URL did not return a valid MIDI header ({suffix}): {url}")
    if suffix == ".mxl" and not payload.startswith(b"PK"):
        raise ValueError(f"URL did not return a valid compressed MXL archive: {url}")
    if suffix == ".pdf" and not payload.startswith(b"%PDF-"):
        raise ValueError(f"URL did not return a valid PDF document: {url}")
    if suffix == ".png" and not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"URL did not return a valid PNG image: {url}")
    if suffix in (".jpg", ".jpeg") and not payload.startswith(b"\xff\xd8\xff"):
        raise ValueError(f"URL did not return a valid JPEG image: {url}")
    if suffix == ".webp" and not (payload.startswith(b"RIFF") and payload[8:12] == b"WEBP"):
        raise ValueError(f"URL did not return a valid WebP image: {url}")


def _download_sheet_url(url: str, dest_dir: Path) -> Path:
    """Safely download a public symbolic or PDF/image score URL (no login/CAPTCHA bypass)."""
    if not _is_http_url(url):
        raise ValueError(f"Unsupported sheet URL scheme: {url!r}")
    parsed = urllib.parse.urlparse(url)
    raw_name = Path(urllib.parse.unquote(parsed.path)).name or "score.musicxml"
    suffix = Path(raw_name).suffix.lower()
    if suffix not in ALLOWED_SHEET_EXTS:
        raise ValueError(
            f"Unsupported sheet format {suffix!r}. Allowed: {sorted(ALLOWED_SHEET_EXTS)}"
        )
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(raw_name).stem)[:48] or "score"
    dest = dest_dir / f"{safe_stem}{suffix}"

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_SHEET_BYTES:
                    raise ValueError(f"Sheet file exceeds 20 MiB limit: {url}")
                chunks.append(chunk)
            payload = b"".join(chunks)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Sheet download failed (HTTP {exc.code}) for {url}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Sheet download failed ({exc.reason}) for {url}") from None

    _validate_sheet_payload(payload, ctype, suffix, url)
    dest.write_bytes(payload)
    return dest


def _search_mutopia_sheet(query: str, artist: str, dest_dir: Path) -> tuple[Path, str] | None:
    """Search public-domain Mutopia Project catalog cleanly without authentication."""
    title_hint, artist_hint = _split_query_title_artist(query, artist)
    # Mutopia hosts Western classical public-domain scores; skip pure CJK pop queries.
    if _CJK_RUN_RE.search(title_hint) and not re.search(r"[A-Za-z]{2,}", title_hint):
        return None
    title_tokens = _tokenize(title_hint)
    artist_tokens = _tokenize(artist_hint)
    if not title_tokens:
        return None

    search_term = urllib.parse.quote_plus(title_hint[:80])
    catalog_url = f"https://www.mutopiaproject.org/cgibin/make-table.cgi?searchingfor={search_term}"
    req = urllib.request.Request(
        catalog_url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            page = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        print(f"[INFO] Mutopia catalog lookup skipped ({exc}).")
        return None

    if any(marker in page.lower() for marker in ("captcha", "cloudflare", "verify you are human")):
        print("[INFO] Mutopia lookup gated by challenge; skipping without bypass.")
        return None

    # Parse table blocks containing direct `.mid` links on mutopiaproject.org
    best_score = 0.0
    best_url = ""
    blocks = re.findall(
        r"<table[^>]*class=[\"']?result-table[^>]*>(.*?)</table>", page, re.I | re.S
    )
    for block in blocks:
        mid_match = re.search(
            r'href=["\'](https?://www\.mutopiaproject\.org/ftp/[^"\']+\.mid)["\']',
            block,
            re.I,
        )
        if not mid_match:
            continue
        mid_url = html.unescape(mid_match.group(1))
        plain = re.sub(r"<[^>]+>", " ", html.unescape(block))
        block_tokens = _tokenize(plain)
        title_hits = len(title_tokens & block_tokens) / float(len(title_tokens))
        artist_hits = (
            len(artist_tokens & block_tokens) / float(len(artist_tokens)) if artist_tokens else 0.0
        )
        # Require strong match so we never grab an unrelated classical piece.
        if title_hits < 0.75:
            continue
        if len(title_tokens) == 1 and artist_tokens and artist_hits < 0.5:
            continue
        score = title_hits * 2.0 + artist_hits * 1.5
        if "piano" in plain.lower():
            score += 0.4
        if score > best_score:
            best_score = score
            best_url = mid_url

    if not best_url:
        return None

    try:
        path = _download_sheet_url(best_url, dest_dir)
        print(f"[INFO] Found public-domain Mutopia score: {best_url}")
        return path, best_url
    except Exception as exc:
        print(f"[INFO] Mutopia candidate download failed ({exc}).")
        return None


def _search_imslp_sheet(query: str, artist: str, dest_dir: Path) -> tuple[Path, str] | None:
    """Search public-domain IMSLP MediaWiki API for direct unauthenticated PDF scores."""
    title_hint, artist_hint = _split_query_title_artist(query, artist)
    title_tokens = _tokenize(title_hint)
    if not title_tokens:
        return None

    srsearch = urllib.parse.quote_plus(f"{title_hint} {artist_hint}".strip()[:100])
    api_url = (
        f"https://imslp.org/api.php?action=query&list=search&srsearch={srsearch}"
        "&srlimit=5&format=json"
    )
    try:
        req = urllib.request.Request(
            api_url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        hits = data.get("query", {}).get("search", [])
    except Exception as exc:
        print(f"[INFO] IMSLP catalog lookup skipped ({exc}).")
        return None

    artist_tokens = _tokenize(artist_hint)
    for hit in hits:
        page_title = str(hit.get("title") or "")
        if not page_title or page_title.lower().startswith("category:"):
            continue
        p_tokens = _tokenize(page_title)
        if len(title_tokens & p_tokens) / float(len(title_tokens)) < 0.7:
            continue
        if artist_tokens and len(artist_tokens & p_tokens) / float(len(artist_tokens)) < 0.5:
            continue
        page_url = f"https://imslp.org/wiki/{urllib.parse.quote(page_title.replace(' ', '_'))}"
        try:
            p_req = urllib.request.Request(
                page_url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"}
            )
            with urllib.request.urlopen(p_req, timeout=12) as resp:
                html_text = resp.read(200_000).decode("utf-8", errors="replace")
        except Exception:
            continue
        if any(m in html_text.lower() for m in ("captcha", "verify you are human", "cloudflare")):
            print("[INFO] IMSLP page gated by challenge; skipping without bypass.")
            return None
        pdf_urls = re.findall(
            r'href=["\'](https?://(?:imslp\.org|petruccimusiclibrary\.ca)/[^"\']+\.pdf)["\']',
            html_text,
            re.I,
        )
        for cand_pdf in pdf_urls[:3]:
            try:
                path = _download_sheet_url(html.unescape(cand_pdf), dest_dir)
                print(f"[INFO] Found public-domain IMSLP PDF score: {cand_pdf}")
                return path, cand_pdf
            except Exception:
                continue
    return None


def _search_github_sheet(query: str, artist: str, dest_dir: Path) -> tuple[Path, str] | None:
    """Search unauthenticated public GitHub repositories for matching symbolic/PDF scores."""
    title_hint, artist_hint = _split_query_title_artist(query, artist)
    if not title_hint:
        return None

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.github+json",
    }
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    search_terms = f"{title_hint} {artist_hint} musicxml OR mxl OR midi OR sheet".strip()[:120]
    api_url = (
        f"https://api.github.com/search/repositories?q={urllib.parse.quote_plus(search_terms)}"
        "&per_page=5"
    )
    try:
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            repos_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = repos_data.get("items") or []
    except Exception as exc:
        print(f"[INFO] GitHub sheet lookup skipped ({exc}).")
        return None

    best_score = -1.0
    best_raw_url = ""
    skip_markers = ("test", "sample", "example", "fixture")

    for repo in items[:3]:
        full_name = str(repo.get("full_name") or "").strip()
        default_branch = str(repo.get("default_branch") or "main").strip()
        repo_size = int(repo.get("size") or 0)
        if not full_name or repo_size > 250_000:
            continue
        tree_url = (
            f"https://api.github.com/repos/{full_name}/git/trees/"
            f"{urllib.parse.quote(default_branch, safe='')}?recursive=1"
        )
        try:
            t_req = urllib.request.Request(tree_url, headers=headers)
            with urllib.request.urlopen(t_req, timeout=10) as resp:
                tree_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
        tree = tree_data.get("tree") or []
        for entry in tree:
            if entry.get("type") != "blob":
                continue
            item_path = str(entry.get("path") or "").strip()
            if not item_path:
                continue
            p_obj = Path(item_path)
            suffix = p_obj.suffix.lower()
            if suffix not in ALLOWED_SHEET_EXTS:
                continue
            lower_parts = {part.lower() for part in p_obj.parts}
            if any(m in lower_parts or m in p_obj.stem.lower() for m in skip_markers):
                continue
            cand_title_text = re.sub(r"[_]+", " ", f"{p_obj.stem} {p_obj.parent.name}").strip()
            matched, t_ov, a_ov = _match_title_and_artist(
                cand_title_text, full_name, title_hint, artist_hint
            )
            if not matched:
                continue
            score = t_ov * 3.0 + a_ov * 1.5
            if suffix in SYMBOLIC_SHEET_EXTS:
                score += 2.0
            if suffix in (".musicxml", ".mxl"):
                score += 0.5
            if score > best_score:
                encoded_path = urllib.parse.quote(item_path, safe="/")
                best_score = score
                best_raw_url = (
                    f"https://raw.githubusercontent.com/{full_name}/"
                    f"{urllib.parse.quote(default_branch, safe='')}/{encoded_path}"
                )

    if not best_raw_url:
        return None
    try:
        path = _download_sheet_url(best_raw_url, dest_dir)
        print(f"[INFO] Found public GitHub score (score={best_score:.2f}): {best_raw_url}")
        return path, best_raw_url
    except Exception as exc:
        print(f"[INFO] GitHub candidate download failed ({exc}).")
        return None


def _resolve_sheet_input(
    sheet_arg: str | None,
    req: RequestSpec,
    dest_dir: Path,
) -> tuple[Path, str] | None:
    """Resolve an explicit `--sheet`, direct score `source_url`, or open-catalog match."""
    if sheet_arg:
        raw = sheet_arg.strip()
        if _is_http_url(raw):
            return _download_sheet_url(raw, dest_dir), raw
        local_p = Path(raw).expanduser().resolve()
        if not local_p.is_file():
            raise FileNotFoundError(f"--sheet path not found: {local_p}")
        if local_p.suffix.lower() not in ALLOWED_SHEET_EXTS:
            raise ValueError(
                f"Unsupported --sheet format {local_p.suffix!r}. "
                f"Allowed: {sorted(ALLOWED_SHEET_EXTS)}"
            )
        return local_p, str(local_p)

    if req.source_url and _url_looks_like_sheet(req.source_url):
        try:
            return _download_sheet_url(req.source_url, dest_dir), req.source_url
        except Exception as exc:
            print(f"[INFO] Direct sheet source_url failed ({exc}); falling back.")
    elif req.source_url and _is_http_url(req.source_url) and not req.sheet_only:
        # User supplied an explicit media URL (e.g. YouTube); honor it instead of guessing a score.
        return None

    hit = _search_mutopia_sheet(req.query, req.artist, dest_dir)
    if hit is not None:
        return hit
    hit = _search_imslp_sheet(req.query, req.artist, dest_dir)
    if hit is not None:
        return hit
    return _search_github_sheet(req.query, req.artist, dest_dir)


def _apply_vocal_masking_window(
    accomp_notes: list[NoteEvent],
    melody_notes: list[NoteEvent],
    min_gap_semitones: int = 3,
) -> tuple[list[NoteEvent], dict[str, int]]:
    """Keep accompaniment strictly below active vocal melody (`>= min_gap_semitones`)."""
    out: list[NoteEvent] = []
    transposed = 0
    dropped = 0
    trimmed = 0

    def min_active_vocal(t0: float, t1: float, pad: float) -> int | None:
        a = t0 - pad
        b = t1 + pad
        active = [m.pitch for m in melody_notes if m.end > a and m.start < b]
        return min(active) if active else None

    for n in sorted(accomp_notes, key=lambda x: (x.start, x.pitch)):
        pitch = n.pitch
        st = n.start
        en = n.end

        v_min = min_active_vocal(st, en, pad=0.03)
        if v_min is not None:
            ceiling = v_min - min_gap_semitones
            if pitch > ceiling:
                entering = [m for m in melody_notes if m.start > st + 0.06 and m.start < en + 0.02]
                if entering and min_active_vocal(st, st + 0.04, 0.015) is None:
                    first_entry = min(m.start for m in entering)
                    en = max(st + 0.04, first_entry - 0.02)
                    trimmed += 1
                else:
                    moved = pitch
                    while moved > ceiling:
                        moved -= 12
                    if moved < 26 or moved > ceiling:
                        dropped += 1
                        continue
                    pitch = moved
                    transposed += 1

        # Hard second pass ensuring no trimmed note grazes an incoming vocal onset.
        v_post = min_active_vocal(st, en, pad=0.012)
        if v_post is not None and pitch > v_post - min_gap_semitones:
            moved = pitch
            while moved > v_post - min_gap_semitones:
                moved -= 12
            if moved < 26 or moved > v_post - min_gap_semitones:
                dropped += 1
                continue
            pitch = moved
            transposed += 1

        if any(abs(prev.start - st) <= 0.035 and prev.pitch == pitch for prev in out):
            dropped += 1
            continue

        out.append(n.model_copy(update={"pitch": clamp_piano_pitch(pitch), "start": st, "end": en}))

    return out, {"transposed": transposed, "dropped": dropped, "trimmed": trimmed}


def _pedal_roll_lh_clusters(lh_notes: list[NoteEvent], max_span: int = 12) -> list[NoteEvent]:
    """Preserve wide chords in LH by gracefully rolling clusters above `max_span`."""
    if not lh_notes:
        return []
    ordered_in = sorted(lh_notes, key=lambda n: (n.start, n.pitch))
    result: list[NoteEvent] = []
    for cluster in group_onset_clusters(ordered_in, tolerance_sec=0.032):
        uniq: dict[int, NoteEvent] = {}
        for n in cluster:
            prev = uniq.get(n.pitch)
            if prev is None or n.end > prev.end:
                uniq[n.pitch] = n
        c_sorted = sorted(uniq.values(), key=lambda n: n.pitch)
        if c_sorted[-1].pitch - c_sorted[0].pitch <= max_span:
            result.extend(c_sorted)
            continue
        groups: list[list[NoteEvent]] = []
        for n in c_sorted:
            if not groups or n.pitch - groups[-1][0].pitch > max_span:
                groups.append([n])
            else:
                groups[-1].append(n)
        for g_idx, grp in enumerate(groups):
            shift = g_idx * 0.055
            for n in grp:
                st = n.start + shift
                en = max(st + 0.06, n.end)
                result.append(n.model_copy(update={"start": st, "end": en, "hand": "LH"}))

    return enforce_hand_span(
        sorted(result, key=lambda n: (n.start, n.pitch)), max_span=max_span, keep_top=False
    )


def _measure_vocal_clearance(
    melody_notes: list[NoteEvent],
    accomp_notes: list[NoteEvent],
    dt: float = 0.01,
) -> tuple[float, float, int]:
    """Return `(% frames NO accomp >= vocal, % NO accomp > vocal-3, total frames)`."""
    if not melody_notes:
        return 100.0, 100.0, 0
    t_min = min(n.start for n in melody_notes)
    t_max = max(n.end for n in melody_notes)
    total = 0
    clear_eq = 0
    clear_3st = 0
    t = t_min
    while t <= t_max:
        active_v = [n.pitch for n in melody_notes if n.start <= t < n.end]
        if active_v:
            total += 1
            v_low = min(active_v)
            active_a = [a.pitch for a in accomp_notes if a.start <= t < a.end]
            if not any(ap >= v_low for ap in active_a):
                clear_eq += 1
            if not any(ap > v_low - 3 for ap in active_a):
                clear_3st += 1
        t += dt
    return 100.0 * clear_eq / max(1, total), 100.0 * clear_3st / max(1, total), total


def _build_default_pedals(
    chords: list[ChordEvent],
    total_end: float,
    tempo_bpm: float,
    beats_per_bar: int = 4,
) -> list[PedalEvent]:
    if chords:
        return [
            PedalEvent(start=c.start + 0.015, end=max(c.start + 0.12, c.end - 0.05), value=110)
            for c in chords
            if c.end - c.start > 0.16
        ]
    bar_sec = (60.0 / max(25.0, tempo_bpm)) * max(2, beats_per_bar)
    pedals: list[PedalEvent] = []
    t = 0.35
    while t < total_end - 0.15:
        p_end = min(total_end, t + bar_sec)
        if p_end - t > 0.2:
            pedals.append(PedalEvent(start=t + 0.015, end=p_end - 0.05, value=108))
        t = p_end
    return pedals


def _extract_midi_cc64_pedals(
    midi_path: Path, shift_sec: float, limit_sec: float, total_end: float
) -> list[PedalEvent]:
    """Read real CC64 sustain pedal intervals from a MIDI score if present."""
    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
    except Exception:
        return []
    pedals: list[PedalEvent] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        down_t: float | None = None
        last_v = 120
        for cc in sorted(inst.control_changes, key=lambda c: c.time):
            if cc.number != 64:
                continue
            raw_t = float(cc.time)
            if raw_t > limit_sec + 1.5:
                break
            t = max(0.0, raw_t + shift_sec)
            if cc.value >= 64 and down_t is None:
                down_t, last_v = t, int(cc.value)
            elif cc.value < 64 and down_t is not None and t > down_t + 0.04:
                pedals.append(PedalEvent(start=down_t, end=min(total_end, t), value=last_v))
                down_t = None
        if down_t is not None and total_end > down_t + 0.08:
            pedals.append(PedalEvent(start=down_t, end=total_end, value=last_v))
    return sorted(pedals, key=lambda p: p.start)


def _prepare_sheet_arrangement(
    score_path: Path,
    req: RequestSpec,
    source_label: str,
    max_duration_sec: float,
) -> tuple[
    PianoArrangement,
    list[NoteEvent],
    list[NoteEvent],
    list[NoteEvent],
    set[tuple[int, int]],
    set[tuple[int, int]],
    dict[str, object],
]:
    """Load symbolic sheet music, arrange with soprano prominence, and enforce playability."""
    parsed = load_symbolic_score(score_path)
    total_input_notes = len(parsed.all_notes)
    if total_input_notes < 4:
        raise ValueError(f"Symbolic score contains too few notes ({total_input_notes}).")

    title_hint, artist_hint = _split_query_title_artist(req.query, req.artist)
    score_title = req.song_title.strip() or (
        parsed.metadata.title
        if parsed.metadata.title and parsed.metadata.title.lower() != score_path.stem.lower()
        else title_hint
    )
    score_artist = artist_hint or (
        parsed.metadata.artist if parsed.metadata.artist != "Unknown" else "Public Score"
    )
    meta = SongMetadata(title=score_title, artist=score_artist, source=source_label)
    opts = ConversionOptions(
        style=ArrangementStyle.BALLAD,
        difficulty=Difficulty.INTERMEDIATE,
        max_hand_span=12,
    )
    arranger = PianoArranger()

    # Trim very long scores cleanly so MP4 stays < 12 MiB and audio concise.
    limit_sec = max(12.0, max_duration_sec - 4.0)

    def clip_notes(items: list[NoteEvent]) -> list[NoteEvent]:
        kept = [n for n in items if n.start < limit_sec]
        return [
            n.model_copy(update={"end": min(limit_sec + 1.5, max(n.start + 0.08, n.end))})
            for n in kept
        ]

    if parsed.kind == "lead_sheet":
        arr = arranger.arrange_lead_sheet(
            melody=clip_notes(parsed.melody_notes or parsed.all_notes),
            chords=[c for c in parsed.chords if c.start < limit_sec],
            tempo_bpm=parsed.tempo_bpm,
            time_signature=parsed.time_signature,
            key_signature=parsed.key_signature,
            options=opts,
            metadata=meta,
        )
    elif parsed.kind == "multi_part":
        arr = arranger.reduce_multi_part(
            all_notes=clip_notes(parsed.all_notes),
            tempo_bpm=parsed.tempo_bpm,
            time_signature=parsed.time_signature,
            key_signature=parsed.key_signature,
            options=opts,
            metadata=meta,
        )
    else:
        arr = arranger.refine_piano(
            rh_notes=clip_notes(parsed.rh_notes),
            lh_notes=clip_notes(parsed.lh_notes),
            tempo_bpm=parsed.tempo_bpm,
            time_signature=parsed.time_signature,
            key_signature=parsed.key_signature,
            options=opts,
            metadata=meta,
            chords=[c for c in parsed.chords if c.start < limit_sec],
        )

    # Shift to clean 0.35 s lead-in
    first_t = min((n.start for n in (*arr.rh_notes, *arr.lh_notes)), default=0.0)
    shift = 0.35 - first_t
    rh_shifted = [
        n.model_copy(
            update={
                "start": (st := max(0.0, n.start + shift)),
                "end": max(st + 0.04, n.end + shift),
                "hand": "RH",
            }
        )
        for n in arr.rh_notes
    ]
    lh_shifted = [
        n.model_copy(
            update={
                "start": (st := max(0.0, n.start + shift)),
                "end": max(st + 0.04, n.end + shift),
                "hand": "LH",
            }
        )
        for n in arr.lh_notes
    ]
    chords_shifted = [
        c.model_copy(
            update={
                "start": (cst := max(0.0, c.start + shift)),
                "end": max(cst + 0.1, c.end + shift),
            }
        )
        for c in arr.chords
        if c.end + shift > 0.05
    ]

    # Soprano / vocal prominence: top voice in each RH cluster sings at cantabile vel 88–114
    # (preserving score dynamic nuance without hammering fff on Salamander SFZ), while inner RH
    # and LH accompaniment rest warmly at vel 40–70 (bass <= 76) with explicit voice roles.
    lead_only: list[NoteEvent] = []
    rh_voiced: list[NoteEvent] = []
    beat_sec = 60.0 / max(25.0, arr.tempo_bpm)
    try:
        bpb = int(arr.time_signature.split("/")[0])
    except Exception:
        bpb = 4
    bar_sec = beat_sec * max(2, bpb)

    total_span = max((n.end for n in rh_shifted), default=1.0)
    for cluster in group_onset_clusters(rh_shifted, tolerance_sec=0.032):
        ordered = sorted(cluster, key=lambda n: n.pitch)
        top = ordered[-1]
        pos_in_bar = (top.start % bar_sec) / max(1e-5, beat_sec)
        accent = 3.5 if pos_in_bar < 0.14 else (1.5 if abs(pos_in_bar - 2.0) < 0.14 else 0.0)
        arch = 6.0 * math.sin(math.pi * min(1.0, max(0.0, top.start / max(1.0, total_span))))
        v_lead = int(
            round(max(88.0, min(114.0, 96.0 + arch + accent + (top.velocity - 80) * 0.35)))
        )
        top_ev = top.model_copy(update={"velocity": v_lead, "hand": "RH", "voice": "vocal_lead"})
        rh_voiced.append(top_ev)
        lead_only.append(top_ev)
        for inner in ordered[:-1]:
            v_in = int(round(max(42.0, min(66.0, 50.0 + (inner.velocity - 60) * 0.25))))
            rh_voiced.append(
                inner.model_copy(update={"velocity": v_in, "hand": "RH", "voice": "rh_harmony"})
            )

    lh_voiced: list[NoteEvent] = []
    for cluster in group_onset_clusters(lh_shifted, tolerance_sec=0.032):
        ordered = sorted(cluster, key=lambda n: n.pitch)
        for idx, n in enumerate(ordered):
            if idx == 0 and n.pitch < 50:
                v_lh = int(round(max(48.0, min(76.0, 58.0 + (n.velocity - 60) * 0.28))))
                role = "lh_bass"
            else:
                v_lh = int(round(max(40.0, min(68.0, 50.0 + (n.velocity - 60) * 0.25))))
                role = "lh_accomp"
            lh_voiced.append(n.model_copy(update={"velocity": v_lh, "hand": "LH", "voice": role}))

    # On lead-sheet scores, carve a light vocal window on generated LH accompaniment.
    mask_stats = {"transposed": 0, "dropped": 0, "trimmed": 0}
    if parsed.kind == "lead_sheet" and lead_only:
        lh_voiced, mask_stats = _apply_vocal_masking_window(
            lh_voiced, lead_only, min_gap_semitones=2
        )

    rh_final = _dedupe_same_pitch_overlaps(
        enforce_hand_span(
            sorted(rh_voiced, key=lambda n: (n.start, n.pitch)), max_span=12, keep_top=True
        ),
        min_gap_sec=0.025,
    )
    lh_final = _dedupe_same_pitch_overlaps(
        _pedal_roll_lh_clusters(lh_voiced, max_span=12),
        min_gap_sec=0.025,
    )

    lead_keys = {_note_key(n) for n in lead_only}
    melody_stem = [n for n in rh_final if n.voice == "vocal_lead" or _note_key(n) in lead_keys]
    accomp_stem = [*lh_final, *[n for n in rh_final if n not in melody_stem]]
    lead_surviving = list(melody_stem)

    if not melody_stem:
        melody_stem = list(rh_final)
        lead_surviving = list(rh_final)
        lead_keys = {_note_key(n) for n in rh_final}
        accomp_stem = list(lh_final)

    total_end = max((n.end for n in (*rh_final, *lh_final)), default=4.0)
    midi_pedals = (
        _extract_midi_cc64_pedals(score_path, shift, limit_sec, total_end)
        if score_path.suffix.lower() in (".mid", ".midi")
        else []
    )
    pedals = midi_pedals or _build_default_pedals(chords_shifted, total_end, arr.tempo_bpm, bpb)

    assert all(21 <= n.pitch <= 108 for n in (*rh_final, *lh_final)), (
        "Out-of-range pitch emitted in sheet arrangement!"
    )
    max_rh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(rh_final)),
        default=0,
    )
    max_lh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(lh_final)),
        default=0,
    )
    assert max_rh_span <= 12 and max_lh_span <= 12, (
        f"Sheet span violated: RH={max_rh_span}, LH={max_lh_span}"
    )
    pct_eq, pct_3st, v_frames = _measure_vocal_clearance(lead_surviving, accomp_stem)

    final_arr = PianoArrangement(
        metadata=meta,
        tempo_bpm=round(float(arr.tempo_bpm), 1),
        time_signature=arr.time_signature,
        key_signature=arr.key_signature,
        rh_notes=rh_final,
        lh_notes=lh_final,
        chords=chords_shifted,
        pedal_events=pedals,
    )
    stats: dict[str, object] = {
        "score_kind": parsed.kind,
        "melody_notes": len(lead_surviving),
        "rh_notes": len(rh_final),
        "lh_notes": len(lh_final),
        "final_notes": len(rh_final) + len(lh_final),
        "max_rh_span": max_rh_span,
        "max_lh_span": max_lh_span,
        "masking_fixes": mask_stats,
        "vocal_clearance_eq_pct": round(pct_eq, 2),
        "vocal_clearance_3st_pct": round(pct_3st, 2),
        "vocal_check_frames": v_frames,
    }
    return final_arr, melody_stem, accomp_stem, lead_surviving, lead_keys, set(), stats


# ---------------------------------------------------------------------------
# Phase 2: Audio download + generalized RTX 5090 vocal-forward cover pipeline
# ---------------------------------------------------------------------------


def _check_ytdlp_error_for_blocks(stderr: str) -> None:
    low = stderr.lower()
    if any(m in low for m in _BOT_BLOCK_MARKERS):
        raise RuntimeError(
            "Source blocked by bot-check, CAPTCHA, or login wall; no bypass attempted."
        )


def _resolve_env_bin(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path(sys.executable).parent / name
    if candidate.is_file():
        return str(candidate)
    return None


def _resolve_node_bin() -> str | None:
    node_bin = shutil.which("node")
    if node_bin:
        return node_bin
    fallback_node = Path.home() / ".local" / "share" / "pi-node" / "current" / "bin" / "node"
    if fallback_node.is_file():
        return str(fallback_node)
    return None


def _score_solo_piano_candidate(
    meta: dict[str, Any],
    title_hint: str,
    artist_hint: str,
) -> float | None:
    """Score a YouTube search result for solo piano cover suitability (`None` = reject)."""
    raw_title = str(meta.get("title") or "")
    raw_channel = str(meta.get("channel") or meta.get("uploader") or "")
    norm_title = _normalize_search_text(raw_title)
    norm_channel = _normalize_search_text(raw_channel)
    combined = f"{norm_title} {norm_channel}"

    matched, title_overlap, artist_overlap = _match_title_and_artist(
        raw_title, raw_channel, title_hint, artist_hint
    )
    if not matched:
        return None

    try:
        dur = float(meta.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    if dur > 0.0 and (dur < 60.0 or dur > 480.0):
        return None

    if not any(m in combined for m in _SOLO_PIANO_TITLE_MARKERS):
        return None

    score = 2.0 * title_overlap
    if dur == 0.0:
        score -= 2.0
    elif 90.0 <= dur <= 420.0:
        score += 2.0
    else:
        score += 0.5

    if any(m in combined for m in _SOLO_PIANO_HUMAN_MARKERS):
        score += 2.5
    if any(m in combined for m in _SOLO_PIANO_SHEET_MARKERS):
        score += 1.5

    if artist_overlap > 0.0:
        score += 1.5 * artist_overlap

    is_mashup = any(m in norm_title for m in _SOLO_PIANO_MASHUP_MARKERS) or bool(
        re.search(r"[a-z0-9\u4e00-\u9fff]\s*\+\s*[a-z0-9\u4e00-\u9fff]", norm_title)
    )
    if is_mashup:
        score -= 5.0
    if any(m in norm_title for m in _SOLO_PIANO_AVOID_MARKERS):
        score -= 4.5
    if any(m in norm_title for m in _SOLO_PIANO_EASY_MARKERS):
        score -= 1.5

    return score if score >= 3.0 else None


def _run_ytdlp_search_json(
    yt_dlp: str,
    node_bin: str | None,
    yt_query: str,
    limit: int,
) -> list[dict[str, Any]]:
    search_cmd = [
        yt_dlp,
        "--no-playlist",
        "--dump-json",
        "--flat-playlist",
        "--no-warnings",
    ]
    if node_bin:
        search_cmd.extend(["--js-runtimes", f"node:{node_bin}"])
    search_cmd.append(f"ytsearch{limit}:{yt_query}")
    proc = subprocess.run(search_cmd, capture_output=True, text=True, timeout=45)
    if proc.returncode != 0:
        _check_ytdlp_error_for_blocks(proc.stderr)
        print(f"[WARN] YouTube search returned {proc.returncode}: {proc.stderr.strip()[-200:]}")
        return []
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _build_yt_search_queries(title_hint: str, artist_hint: str, suffix: str = "") -> list[str]:
    clean_t = _strip_query_noise(title_hint)
    clean_a = _strip_query_noise(artist_hint)
    queries: list[str] = []
    # Only quote the title when separated from the artist; never quote an unsplit "Title Artist".
    if clean_t and clean_a and '"' not in clean_t:
        q1 = " ".join(p for p in (f'"{clean_t}"', clean_a, suffix) if p)
        queries.append(q1)
    q2 = " ".join(p for p in (clean_t, clean_a, suffix) if p)
    if q2 and q2 not in queries:
        queries.append(q2)
    return queries


def _fetch_solo_piano_cover_ytdlp(
    req: RequestSpec,
    work_dir: Path,
    match_out: dict[str, Any] | None = None,
) -> tuple[Path, str, str, str] | None:
    """Search & download a matching solo piano cover via unauthenticated `yt-dlp`."""
    yt_dlp = _resolve_env_bin("yt-dlp")
    ffmpeg_bin = resolve_ffmpeg()
    if not yt_dlp or not ffmpeg_bin:
        return None

    title_hint, artist_hint = _split_query_title_artist(req.query, req.artist)
    has_cjk = bool(_CJK_RUN_RE.search(f"{title_hint} {artist_hint}"))
    suffix = "piano cover 钢琴版" if has_cjk else "piano cover"
    node_bin = _resolve_node_bin()

    candidates: list[tuple[float, str, str, str, str]] = []
    seen_urls: set[str] = set()
    for search_q in _build_yt_search_queries(title_hint, artist_hint, suffix):
        try:
            metas = _run_ytdlp_search_json(yt_dlp, node_bin, search_q, limit=15)
        except RuntimeError:
            raise
        except Exception as exc:
            print(f"[WARN] Solo piano search skipped ({exc}).")
            continue
        for meta in metas:
            entry_url = meta.get("url") or meta.get("webpage_url") or ""
            vid = meta.get("id") or ""
            if not entry_url.startswith("http") and vid:
                entry_url = f"https://www.youtube.com/watch?v={vid}"
            if not entry_url or entry_url in seen_urls:
                continue
            seen_urls.add(entry_url)
            score = _score_solo_piano_candidate(meta, title_hint, artist_hint)
            if score is None:
                continue
            ch = str(meta.get("channel") or meta.get("uploader") or "").strip()
            cand_title = str(meta.get("title") or title_hint).strip()
            cand_artist = artist_hint or ch or "Artist"
            candidates.append((score, entry_url, cand_title, cand_artist, ch))
        if candidates:
            break

    if not candidates:
        print(f"[INFO] No qualifying solo piano cover found for {req.query!r}.")
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)

    downloaded: Path | None = None
    selected_url = ""
    selected_artist = ""
    selected_title = ""
    selected_channel = ""
    selected_score = 0.0
    for attempt_idx, (score, cand_url, cand_title, cand_artist, cand_ch) in enumerate(
        candidates[:3], start=1
    ):
        for stale in work_dir.glob("solo_piano_raw.*"):
            if stale.is_file():
                stale.unlink()
        raw_out = work_dir / "solo_piano_raw.%(ext)s"
        dl_cmd = [yt_dlp, "--no-playlist", "--no-warnings"]
        if node_bin:
            dl_cmd.extend(["--js-runtimes", f"node:{node_bin}"])
        dl_cmd.extend(["-f", "bestaudio/best", "-o", str(raw_out), cand_url])
        try:
            dl = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=180)
        except Exception as exc:
            print(f"[WARN] Solo piano attempt {attempt_idx} error for {cand_url}: {exc}")
            continue
        if dl.returncode != 0:
            _check_ytdlp_error_for_blocks(dl.stderr)
            print(
                f"[WARN] Solo piano attempt {attempt_idx} failed for {cand_url}: "
                f"{dl.stderr.strip()[-200:]}"
            )
            continue
        found = [
            p for p in work_dir.glob("solo_piano_raw.*") if p.is_file() and p.suffix != ".part"
        ]
        if found:
            downloaded = found[0]
            selected_url = cand_url
            selected_artist = cand_artist
            selected_title = cand_title
            selected_channel = cand_ch
            selected_score = score
            print(
                f"[INFO] Selected solo piano cover (score={score:.2f}, channel={cand_ch!r}): "
                f"{cand_title} ({cand_url})"
            )
            break

    if downloaded is None:
        return None

    wav_out = work_dir / "solo_piano_source.wav"
    dec = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(downloaded),
            "-ar",
            str(ANALYSIS_SAMPLE_RATE),
            "-ac",
            "2",
            str(wav_out),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if dec.returncode != 0 or not wav_out.exists():
        print(f"[WARN] ffmpeg decode failed for solo piano cover: {dec.stderr.strip()[-200:]}")
        return None

    if match_out is not None:
        match_out.clear()
        match_out.update(
            {
                "url": selected_url,
                "title": selected_title,
                "channel": selected_channel,
                "score": round(selected_score, 3),
            }
        )
    return wav_out, title_hint, selected_artist, selected_url


def _probe_ytdlp_url_metadata(
    yt_dlp: str,
    node_bin: str | None,
    url: str,
) -> dict[str, Any]:
    """Probe single-URL video title/channel/duration without downloading."""
    cmd = [yt_dlp, "--no-playlist", "--dump-json", "--skip-download", "--no-warnings"]
    if node_bin:
        cmd.extend(["--js-runtimes", f"node:{node_bin}"])
    cmd.append(url)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except Exception:
        return {}
    if proc.returncode != 0:
        _check_ytdlp_error_for_blocks(proc.stderr)
        return {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return {}


def _fetch_audio_ytdlp(
    req: RequestSpec,
    work_dir: Path,
    match_out: dict[str, Any] | None = None,
) -> tuple[Path, str, str, str]:
    """Fetch audio via standard unauthenticated `yt-dlp`. Returns `(wav_path, title, artist, src_url)`."""
    yt_dlp = _resolve_env_bin("yt-dlp")
    if not yt_dlp:
        raise RuntimeError("yt-dlp is not installed in the active environment.")
    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg (or imageio-ffmpeg) is required to decode audio.")

    title_hint, artist_hint = _split_query_title_artist(req.query, req.artist)
    allow_instrumental = "instrumental" in req.notes.lower() or "karaoke" in req.notes.lower()
    want_live = any(
        tok in f"{req.query} {req.notes}".lower()
        for tok in ("live", "现场", "concert", "演唱会", "音乐会")
    )
    live_tokens = (
        "现场",
        "现场版",
        "纯享",
        "歌手",
        "live",
        "concert",
        "演唱会",
        "音乐会",
        "饭拍",
        "fancam",
        "改编",
        "翻唱",
        "reaction",
    )

    selected_url = ""
    found_title = req.song_title.strip() or title_hint
    found_artist = artist_hint
    selected_channel = ""
    selected_score = 0.0

    node_bin = _resolve_node_bin()
    candidates_list: list[tuple[float, str, str, str, str]] = []

    if req.source_url and _is_http_url(req.source_url):
        direct_url = req.source_url.strip()
        meta = _probe_ytdlp_url_metadata(yt_dlp, node_bin, direct_url)
        probed_title = str(meta.get("title") or "").strip() or found_title
        probed_channel = str(meta.get("channel") or meta.get("uploader") or "").strip()
        probed_artist = found_artist or (
            re.sub(r"\s*-\s*Topic$", "", probed_channel, flags=re.I).strip()
            if probed_channel
            else ""
        )
        candidates_list.append((10.0, direct_url, probed_title, probed_artist, probed_channel))
    else:
        seen_urls: set[str] = set()
        for search_q in _build_yt_search_queries(title_hint, artist_hint):
            metas = _run_ytdlp_search_json(yt_dlp, node_bin, search_q, limit=12)
            for meta in metas:
                entry_url = meta.get("url") or meta.get("webpage_url") or ""
                vid = meta.get("id") or ""
                if not entry_url.startswith("http") and vid:
                    entry_url = f"https://www.youtube.com/watch?v={vid}"
                if not entry_url or entry_url in seen_urls:
                    continue
                seen_urls.add(entry_url)
                t_str = str(meta.get("title") or "")
                ch = str(meta.get("channel") or meta.get("uploader") or "")
                matched, title_ov, artist_ov = _match_title_and_artist(
                    t_str, ch, title_hint, artist_hint
                )
                if not matched:
                    continue
                t_low = _normalize_search_text(t_str)
                dur = float(meta.get("duration") or 0.0)
                score = 4.0 * title_ov + 1.5 * artist_ov
                if 50.0 <= dur <= 420.0:
                    score += 2.5
                elif dur > 540.0 or (0.0 < dur < 40.0):
                    score -= 5.0
                if any(tok in t_low for tok in _AVOID_TITLE_TOKENS) and (
                    not allow_instrumental or "karaoke" not in t_low
                ):
                    score -= 4.0
                if not allow_instrumental and "伴奏" in t_low:
                    score -= 4.0
                if not want_live and any(tok in t_low for tok in live_tokens):
                    score -= 2.5
                if any(
                    k in t_low for k in ("official audio", "official video", "official mv", "lyric")
                ):
                    score += 1.2
                if "topic" in ch.lower():
                    score += 1.5
                if not want_live and t_str.strip().lower() == title_hint.strip().lower():
                    score += 1.5
                cand_title = t_str or found_title
                cand_artist = artist_hint or (
                    re.sub(r"\s*-\s*Topic$", "", ch, flags=re.I).strip() if ch else ""
                )
                candidates_list.append((score, entry_url, cand_title, cand_artist, ch))
            if candidates_list:
                break

        if not candidates_list:
            raise RuntimeError(
                f"No accurate matching public audio result found for {req.query!r}. "
                "Try 'Title — Artist' or paste a verified YouTube URL."
            )
        candidates_list.sort(key=lambda item: item[0], reverse=True)

    downloaded: Path | None = None
    last_err = ""
    for attempt_idx, (score, cand_url, cand_title, cand_artist, cand_ch) in enumerate(
        candidates_list[:3], start=1
    ):
        for stale in work_dir.glob("source_audio.*"):
            if stale.is_file():
                stale.unlink()
        raw_audio = work_dir / "source_audio.%(ext)s"
        dl_cmd = [
            yt_dlp,
            "--no-playlist",
            "--no-warnings",
        ]
        if node_bin:
            dl_cmd.extend(["--js-runtimes", f"node:{node_bin}"])
        dl_cmd.extend(["-f", "bestaudio/best", "-o", str(raw_audio), cand_url])
        dl = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=180)
        if dl.returncode != 0:
            _check_ytdlp_error_for_blocks(dl.stderr)
            last_err = f"yt-dlp download failed ({dl.returncode}): {dl.stderr.strip()[-400:]}"
            print(f"[WARN] Audio attempt {attempt_idx} failed for {cand_url}: {last_err}")
            continue
        found = [p for p in work_dir.glob("source_audio.*") if p.is_file() and p.suffix != ".part"]
        if found:
            downloaded = found[0]
            selected_url = cand_url
            found_title = cand_title
            found_artist = cand_artist
            selected_channel = cand_ch
            selected_score = score
            print(
                f"[INFO] Selected source audio (score={score:.2f}, channel={cand_ch!r}): "
                f"{cand_title} ({cand_url})"
            )
            break
        last_err = "yt-dlp completed without producing an audio file."

    if downloaded is None:
        raise RuntimeError(last_err or "yt-dlp failed to download any candidate audio.")

    full_wav = work_dir / "full_song.wav"
    dec = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(downloaded),
            "-ar",
            str(ANALYSIS_SAMPLE_RATE),
            "-ac",
            "2",
            str(full_wav),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if dec.returncode != 0 or not full_wav.exists():
        raise RuntimeError(f"ffmpeg decode failed: {dec.stderr.strip()[-400:]}")

    if match_out is not None:
        match_out.clear()
        match_out.update(
            {
                "url": selected_url,
                "title": found_title,
                "channel": selected_channel,
                "score": round(selected_score, 3),
            }
        )
    return full_wav, found_title, found_artist or "Artist", selected_url


def _detect_key_ks(audio_mono: np.ndarray, sr: int) -> KeyEstimate:
    """Detect major/minor key via Krumhansl-Schmuckler CQT chroma correlation."""
    if len(audio_mono) < sr:
        return KeyEstimate("C", 0, False, set(_MAJOR_SCALE_INTERVALS), 0.0)
    chroma = librosa.feature.chroma_cqt(y=audio_mono, sr=sr, hop_length=1024)
    profile = np.mean(chroma, axis=1)
    if np.std(profile) < 1e-8:
        return KeyEstimate("C", 0, False, set(_MAJOR_SCALE_INTERVALS), 0.0)

    best_corr = -2.0
    best_tonic = 0
    best_minor = False
    for tonic in range(12):
        maj_rot = np.roll(_KS_MAJOR, tonic)
        min_rot = np.roll(_KS_MINOR, tonic)
        c_maj = float(np.corrcoef(profile, maj_rot)[0, 1])
        c_min = float(np.corrcoef(profile, min_rot)[0, 1])
        if c_maj > best_corr:
            best_corr = c_maj
            best_tonic = tonic
            best_minor = False
        if c_min > best_corr:
            best_corr = c_min
            best_tonic = tonic
            best_minor = True

    if best_minor:
        name = f"{_MINOR_PC_NAMES[best_tonic]}m"
        scale = {(best_tonic + iv) % 12 for iv in _MINOR_SCALE_INTERVALS}
    else:
        name = _MAJOR_PC_NAMES[best_tonic]
        scale = {(best_tonic + iv) % 12 for iv in _MAJOR_SCALE_INTERVALS}
    return KeyEstimate(name, best_tonic, best_minor, scale, round(best_corr, 3))


def _separate_stems_demucs(full_wav: Path, work_dir: Path, device: str) -> tuple[Path, Path, Path]:
    """Separate `(vocals.wav, bass.wav, backing_wav)` using `demucs`."""
    demucs_bin = _resolve_env_bin("demucs")
    if not demucs_bin:
        raise RuntimeError("demucs is required for audio stem separation.")

    stems_root = work_dir / "stems"
    last_err = ""
    for model_name in ("htdemucs_6s", "htdemucs"):
        cmd = [
            demucs_bin,
            "-n",
            model_name,
            "-d",
            device,
            "-o",
            str(stems_root),
            str(full_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
        if proc.returncode == 0:
            sdir = stems_root / model_name / full_wav.stem
            vox = sdir / "vocals.wav"
            bass = sdir / "bass.wav"
            other = sdir / "other.wav"
            if vox.exists() and bass.exists():
                # Build harmonic backing mix from all non-vocal, non-drum stems
                acc_parts: list[np.ndarray] = []
                sr_ref = ANALYSIS_SAMPLE_RATE
                for part_name in ("bass", "guitar", "piano", "other"):
                    p = sdir / f"{part_name}.wav"
                    if p.exists():
                        data, sr_ref = sf.read(str(p), dtype="float32", always_2d=True)
                        acc_parts.append(data)
                if acc_parts:
                    min_len = min(len(a) for a in acc_parts)
                    harm = np.sum([a[:min_len] for a in acc_parts], axis=0)
                    pk = float(np.max(np.abs(harm)))
                    if pk > 0.95:
                        harm *= 0.95 / pk
                    backing_wav = sdir / "backing_harmonic.wav"
                    sf.write(str(backing_wav), harm, sr_ref, subtype="PCM_16")
                    return vox, bass, backing_wav
                return vox, bass, other
        last_err = proc.stderr.strip()[-500:]
    raise RuntimeError(f"demucs stem separation failed: {last_err}")


def _track_beats_and_meter(
    full_wav: Path, device: str
) -> tuple[float, np.ndarray, np.ndarray, int]:
    """Track beats & downbeats via `beat_this` (fallback `librosa`), plus meter (3/4 or 4/4)."""
    tracker = None
    try:
        from beat_this.inference import File2Beats

        tracker = File2Beats(checkpoint_path="final0", dbn=False, device=device)
        beats, downbeats = tracker(str(full_wav))
        beats_arr = np.asarray(beats, dtype=np.float64)
        downbeats_arr = np.asarray(downbeats, dtype=np.float64)
        if beats_arr.size >= 4:
            diffs = np.diff(beats_arr)
            valid_d = diffs[(diffs > 0.2) & (diffs < 1.6)]
            med_ibi = (
                float(np.median(valid_d)) if valid_d.size else float(np.median(diffs[diffs > 0]))
            )
            bpm = float(np.clip(60.0 / max(med_ibi, 1e-3), 40.0, 220.0))
            if downbeats_arr.size < 3:
                downbeats_arr = beats_arr[::4]
            # Infer beats per bar (3 vs 4) from median beats between downbeats
            counts: list[int] = []
            for d0, d1 in zip(downbeats_arr[:-1], downbeats_arr[1:], strict=True):
                c = int(np.sum((beats_arr >= d0 - 0.05) & (beats_arr < d1 - 0.05)))
                if 2 <= c <= 6:
                    counts.append(c)
            bpb = 3 if (counts and int(round(float(np.median(counts)))) == 3) else 4
            return bpm, beats_arr, downbeats_arr, bpb
    except Exception as exc:
        print(f"[INFO] beat_this fallback to librosa ({exc}).")
    finally:
        if tracker is not None:
            del tracker
            _release_gpu_memory()

    # Direct librosa CPU fallback (avoid double-attempting beat_this).
    y, sr = librosa.load(str(full_wav), sr=22050, mono=True)
    duration = len(y) / max(1, sr)
    tempo_bpm = 120.0
    beat_times = np.array([], dtype=np.float64)
    if len(y) >= sr // 2 and float(np.max(np.abs(y))) > 1e-5:
        try:
            tempo_est, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            tempo_arr = np.atleast_1d(tempo_est)
            if tempo_arr.size and np.isfinite(tempo_arr[0]) and float(tempo_arr[0]) > 20.0:
                tempo_bpm = float(np.clip(float(tempo_arr[0]), 40.0, 220.0))
            beat_times = librosa.frames_to_time(beat_frames, sr=sr).astype(np.float64)
        except Exception:
            beat_times = np.array([], dtype=np.float64)
    if beat_times.size < 2:
        step = 60.0 / tempo_bpm
        end_t = max(duration, step * 2.0)
        beat_times = np.arange(0.0, end_t + step * 0.5, step, dtype=np.float64)
        if beat_times.size < 2:
            beat_times = np.array([0.0, step], dtype=np.float64)
    return float(tempo_bpm), beat_times, beat_times[::4], 4


def _select_highlight_bars(
    downbeats: np.ndarray,
    vocals_wav: Path,
    full_wav: Path,
    max_duration_sec: float,
) -> tuple[int, int, float, float]:
    """Select an expressive bar-aligned highlight window (`<= max_duration_sec - 5.5 s`)."""
    info = sf.info(str(full_wav))
    total_dur = float(info.duration)
    target_cap = max(20.0, max_duration_sec - 5.5)

    if len(downbeats) < 3:
        end_t = min(total_dur, target_cap)
        return 0, 1, 0.0, end_t

    first_db = float(downbeats[0])
    last_db = float(downbeats[-1])
    if (last_db - first_db) <= target_cap:
        return 0, len(downbeats) - 1, first_db, last_db

    # Read native PCM via libsndfile (~30x faster than librosa.load resampling).
    v_raw, sr_v = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
    y_vox = np.mean(v_raw, axis=1)
    f_raw, sr_f = sf.read(str(full_wav), dtype="float32", always_2d=True)
    y_full = np.mean(f_raw, axis=1)

    n_bars = len(downbeats) - 1
    bar_vox_rms = np.zeros(n_bars, dtype=np.float64)
    bar_full_rms = np.zeros(n_bars, dtype=np.float64)
    for b in range(n_bars):
        i0 = max(0, int(downbeats[b] * sr_v))
        i1 = min(len(y_vox), int(downbeats[b + 1] * sr_v))
        if i1 > i0:
            bar_vox_rms[b] = float(np.sqrt(np.mean(y_vox[i0:i1] ** 2)))
        j0 = max(0, int(downbeats[b] * sr_f))
        j1 = min(len(y_full), int(downbeats[b + 1] * sr_f))
        if j1 > j0:
            bar_full_rms[b] = float(np.sqrt(np.mean(y_full[j0:j1] ** 2)))

    # Normalize energies; prioritize genuinely sung vocal sections over loud instrumental outros.
    vn = bar_vox_rms / max(1e-6, float(np.percentile(bar_vox_rms, 95)))
    fn = bar_full_rms / max(1e-6, float(np.percentile(bar_full_rms, 95)))
    bar_score = 0.72 * np.clip(vn, 0.0, 1.3) + 0.28 * np.clip(fn, 0.0, 1.3)

    best_score = -1.0
    fb_end = min(
        n_bars, max(1, int(np.searchsorted(downbeats, first_db + target_cap, side="right")) - 1)
    )
    best_pair = (0, fb_end)
    min_span = min(52.0, target_cap * 0.72)
    for s_bar in range(n_bars):
        t0 = float(downbeats[s_bar])
        e_bar = int(np.searchsorted(downbeats, t0 + target_cap, side="right")) - 1
        e_bar = min(n_bars, e_bar)
        span_sec = float(downbeats[e_bar]) - t0
        if span_sec < min_span or e_bar <= s_bar + 4:
            continue
        seg = bar_score[s_bar:e_bar]
        mean_sc = float(np.mean(seg))
        peak_sc = float(np.percentile(seg, 85))
        vox_active = float(np.mean(vn[s_bar:e_bar] > 0.18))
        # Reward complete windows (~90-100% of target_cap) so short song-end stubs don't win.
        fill_bonus = 0.35 * min(1.0, span_sec / max(1.0, target_cap * 0.90))
        arc_bonus = 0.12 if (0.15 * total_dur <= t0 <= 0.65 * total_dur) else 0.0
        total_sc = mean_sc + 0.40 * peak_sc + 0.60 * vox_active + fill_bonus + arc_bonus
        if total_sc > best_score:
            best_score = total_sc
            best_pair = (s_bar, e_bar)

    sb, eb = best_pair
    return sb, eb, float(downbeats[sb]), float(downbeats[eb])


def _smooth_voiced_runs(arr: np.ndarray, gap_max: int = 2, kernel: int = 7) -> np.ndarray:
    out = arr.copy()
    idx = np.flatnonzero(~np.isnan(arr))
    if len(idx) == 0:
        return out
    st = 0
    for j in range(1, len(idx) + 1):
        if j == len(idx) or idx[j] - idx[j - 1] > gap_max + 1:
            seg_i = idx[st:j]
            vals = arr[seg_i]
            if len(vals) >= 3:
                w = min(kernel, len(vals) if len(vals) % 2 == 1 else len(vals) - 1)
                out[seg_i] = median_filter(vals, size=max(3, w), mode="nearest")
            st = j
    return out


def _snap_pitch_to_harmony(pitch_float: float, allowed_pcs: set[int]) -> int:
    rounded = int(round(pitch_float))
    if rounded % 12 in allowed_pcs:
        return rounded
    cands = [c for c in (rounded - 1, rounded + 1) if c % 12 in allowed_pcs]
    if cands:
        return min(cands, key=lambda c: abs(c - pitch_float))
    return rounded


def _bar_position(t_abs: float, downbeats: np.ndarray) -> float:
    if len(downbeats) < 2:
        return 0.0
    idx = int(np.searchsorted(downbeats, t_abs, side="right")) - 1
    idx = max(0, min(len(downbeats) - 2, idx))
    t0 = float(downbeats[idx])
    t1 = float(downbeats[idx + 1])
    return idx + (t_abs - t0) / max(0.1, t1 - t0)


def _chord_pcs_at(t_abs: float, chords_abs: list[ChordEvent], diatonic: set[int]) -> set[int]:
    for c in chords_abs:
        if c.start <= t_abs < c.end:
            if c.quality in ("min", "m7", "dim"):
                ivs = (
                    (0, 3, 7, 10)
                    if c.quality == "m7"
                    else ((0, 3, 6) if c.quality == "dim" else (0, 3, 7))
                )
            elif c.quality == "7":
                ivs = (0, 4, 7, 10)
            else:
                ivs = (0, 4, 7)
            return diatonic | {(c.root_pc + iv) % 12 for iv in ivs}
    return diatonic


def _extract_vocal_f0_array(
    vocals_wav: Path, device: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(f0_hz, times_sec, rms_10ms, y16)` using `torchfcpe` (fallback `librosa.pyin`)."""
    y16, _ = librosa.load(str(vocals_wav), sr=16000, mono=True)
    hop = 160  # 10 ms hop
    rms_s = librosa.feature.rms(y=y16, frame_length=1024, hop_length=hop)[0]

    model = None
    try:
        import torch
        from torchfcpe import spawn_bundled_infer_model

        model = spawn_bundled_infer_model(device=device)
        wav_t = torch.from_numpy(y16.astype(np.float32)).unsqueeze(0).unsqueeze(-1).to(device)
        with torch.inference_mode():
            f0 = model.infer(
                wav_t,
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=85.0,
                f0_max=1050.0,
            )
        f0_np = f0.squeeze().detach().cpu().numpy().astype(np.float64)
        hop_sec = (len(y16) / 16000.0) / max(1, len(f0_np))
        times = np.arange(len(f0_np)) * hop_sec
        n_min = min(len(f0_np), len(rms_s), len(times))
        return f0_np[:n_min], times[:n_min], rms_s[:n_min].astype(np.float64), y16
    except Exception as exc:
        print(f"[INFO] torchfcpe unavailable ({exc}); falling back to librosa.pyin.")
    finally:
        if model is not None:
            del model
            _release_gpu_memory()

    f0_hz, voiced_flag, voiced_prob = librosa.pyin(
        y16.astype(np.float32),
        fmin=85.0,
        fmax=1050.0,
        sr=16000,
        hop_length=hop,
    )
    f0_np = np.where(
        np.asarray(voiced_flag, dtype=bool) & (np.nan_to_num(voiced_prob, nan=0.0) >= 0.35),
        np.nan_to_num(f0_hz, nan=0.0),
        0.0,
    ).astype(np.float64)
    times = librosa.times_like(f0_np, sr=16000, hop_length=hop)
    n_min = min(len(f0_np), len(rms_s), len(times))
    return f0_np[:n_min], times[:n_min], rms_s[:n_min].astype(np.float64), y16


def _extract_clean_vocal_melody(
    vocals_wav: Path,
    downbeats: np.ndarray,
    key_est: KeyEstimate,
    chords_abs: list[ChordEvent],
    t_slice_start: float,
    t_slice_end: float,
    lead_in_sec: float,
    peak_bars: set[int],
    device: str,
) -> tuple[list[NoteEvent], list[NoteEvent], dict[str, object]]:
    """Generalized clean soprano vocal melody extractor + climax lower-octave doubles."""
    sr16 = 16000
    hop = 160
    n_fft = 2048

    f0, vt, rms_s, y16 = _extract_vocal_f0_array(vocals_wav, device)
    stft_mag = np.abs(librosa.stft(y16, n_fft=n_fft, hop_length=hop))
    onset_env = librosa.onset.onset_strength(y=y16, sr=sr16, hop_length=hop)
    n = min(len(f0), len(vt), len(rms_s), stft_mag.shape[1], len(onset_env))
    f0, vt, rms_s, onset_env = f0[:n], vt[:n], rms_s[:n], onset_env[:n]

    i_start = int(np.searchsorted(vt, t_slice_start))
    i_end = min(n, int(np.searchsorted(vt, t_slice_end)))

    def bin_mag(frame_idx: int, freq_hz: float) -> float:
        if frame_idx < 0 or frame_idx >= stft_mag.shape[1]:
            return 0.0
        if freq_hz <= 50.0 or freq_hz >= sr16 * 0.5 - 50.0:
            return 0.0
        b = freq_hz * n_fft / sr16
        b0 = max(0, int(math.floor(b)) - 1)
        b1 = min(stft_mag.shape[0], int(math.ceil(b)) + 2)
        return float(stft_mag[b0:b1, frame_idx].max())

    def to_rel(t_abs: float) -> float:
        return max(0.0, (t_abs - t_slice_start) + lead_in_sec)

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr16,
        hop_length=hop,
        backtrack=False,
        delta=0.14,
        wait=7,
        pre_max=3,
        post_max=3,
    )
    onset_set = {int(f) for f in onset_frames}

    # Adaptive RMS gate based on active slice energy
    slice_rms = rms_s[i_start:i_end]
    active_p75 = float(np.percentile(slice_rms, 75)) if slice_rms.size else 0.05
    rms_gate = float(np.clip(0.30 * active_p75, 0.016, 0.045))
    voiced = (f0 > 75.0) & (rms_s >= rms_gate)
    midi_f = np.full(n, np.nan, dtype=np.float64)
    midi_f[voiced] = librosa.hz_to_midi(f0[voiced])

    # STFT harmonic-ratio octave verification
    stft_oct_fixes = 0
    for i in range(max(0, i_start - 10), min(n, i_end + 10)):
        if not voiced[i]:
            continue
        hz = float(f0[i])
        m_f = bin_mag(i, hz)
        m_2f = bin_mag(i, hz * 2.0)
        m_half = bin_mag(i, hz * 0.5)
        if midi_f[i] < 61.5 and m_f < 0.55 * m_2f:
            midi_f[i] += 12.0
            stft_oct_fixes += 1
        elif midi_f[i] > 69.5 and m_half > 0.72 * m_f:
            midi_f[i] -= 12.0
            stft_oct_fixes += 1

    # Phrase-consistent octave smoothing (2 passes, >= 10 st jump check)
    midi_oct = midi_f.copy()
    ctx_oct_fixes = 0
    for _pass in range(2):
        ref = midi_oct.copy()
        for i in range(i_start, i_end):
            if np.isnan(ref[i]):
                continue
            win = ref[max(i_start, i - 100) : min(i_end, i + 101)]
            val = win[~np.isnan(win)]
            if val.size < 15:
                continue
            ctx = float(np.percentile(val, 65))
            diff = midi_oct[i] - ctx
            if diff <= -10.5:
                midi_oct[i] += 12.0
                ctx_oct_fixes += 1
            elif diff >= 10.5:
                midi_oct[i] -= 12.0
                ctx_oct_fixes += 1

    midi_sm = _smooth_voiced_runs(midi_oct, gap_max=2, kernel=7)

    # Fixed-anchor syllable segmentation aligned to vocal spectral flux
    segments: list[tuple[int, int, np.ndarray]] = []
    cur_s: int | None = None
    cur_p: list[float] = []
    for i in range(i_start, i_end):
        p = midi_sm[i]
        if np.isnan(p):
            if cur_s is not None:
                segments.append((cur_s, i, np.asarray(cur_p, dtype=np.float64)))
                cur_s, cur_p = None, []
            continue
        if cur_s is None:
            cur_s, cur_p = i, [float(p)]
        else:
            anchor = float(np.median(cur_p))
            is_onset = (i in onset_set) and (i - cur_s >= 9)
            is_step = abs(float(p) - anchor) >= 0.72 and (i - cur_s >= 5)
            if is_onset or is_step:
                segments.append((cur_s, i, np.asarray(cur_p, dtype=np.float64)))
                cur_s, cur_p = i, [float(p)]
            else:
                cur_p.append(float(p))
    if cur_s is not None:
        segments.append((cur_s, i_end, np.asarray(cur_p, dtype=np.float64)))

    # Keep syllables >= 80 ms & validate against detected key + active chord tones
    raw_notes: list[list[float]] = []
    for s_i, e_i, ps in segments:
        if (e_i - s_i) < 8:
            continue
        med_f = float(np.median(ps))
        t_mid = float(vt[(s_i + e_i) // 2])
        allowed = _chord_pcs_at(t_mid, chords_abs, key_est.diatonic_pcs)
        p_round = int(round(med_f))
        if p_round % 12 not in key_est.diatonic_pcs:
            if p_round % 12 in allowed and (e_i - s_i) >= 18 and abs(med_f - p_round) <= 0.30:
                pitch_raw = p_round
            else:
                pitch_raw = _snap_pitch_to_harmony(med_f, key_est.diatonic_pcs)
        else:
            pitch_raw = p_round
        t_s = float(vt[s_i])
        t_e = float(vt[e_i - 1] + 0.01)
        raw_notes.append([t_s, t_e, float(pitch_raw), float(np.mean(rms_s[s_i:e_i]))])

    merged: list[list[float]] = []
    for item in raw_notes:
        if merged and int(merged[-1][2]) == int(item[2]) and (item[0] - merged[-1][1]) <= 0.055:
            merged[-1][1] = item[1]
            merged[-1][3] = 0.5 * (merged[-1][3] + item[3])
        else:
            merged.append(item)

    if not merged:
        return [], [], {"melody_notes": 0}

    # Adaptive octave shift placing vocal line cleanly in the singing soprano register (median ~74)
    raw_med = float(np.median([m[2] for m in merged]))
    best_shift = 0
    best_dist = abs(raw_med - 75.0)
    for sh in (-12, 0, 12, 24):
        d = abs((raw_med + sh) - 75.0)
        if d < best_dist:
            best_dist = d
            best_shift = sh

    rms_vals = np.array([m[3] for m in merged], dtype=np.float64)
    r_p15 = float(np.percentile(rms_vals, 15))
    r_p95 = float(np.percentile(rms_vals, 95))
    slice_dur = max(1.0, t_slice_end - t_slice_start)

    rng = np.random.default_rng(20261215)
    melody_notes: list[NoteEvent] = []
    climax_doubles: list[NoteEvent] = []
    n_mel = len(merged)

    for idx, (t_s, t_e, p_f, r_mean) in enumerate(merged):
        soprano_pitch = clamp_piano_pitch(int(round(p_f)) + best_shift)
        # Keep extreme outlier syllables cleanly inside comfortable singing piano register
        while soprano_pitch < 58:
            soprano_pitch += 12
        while soprano_pitch > 92:
            soprano_pitch -= 12

        bar_f = _bar_position(t_s, downbeats)
        bar_idx = int(math.floor(bar_f))
        bar_phase = bar_f - bar_idx
        u = max(0.0, min(1.0, (t_s - t_slice_start) / slice_dur))
        arch = math.sin(math.pi * u)
        rms_norm = max(0.0, min(1.0, (r_mean - r_p15) / max(1e-5, r_p95 - r_p15)))
        accent = 2.0 if (bar_phase < 0.09 or abs(bar_phase - 0.5) < 0.06) else 0.0
        target_v = (
            106.0
            + 10.0 * arch
            + (3.0 if bar_idx in peak_bars else 0.0)
            + 5.0 * (rms_norm - 0.5)
            + accent
            + float(rng.normal(0.0, 1.2))
        )
        vel = int(round(max(102.0, min(124.0, target_v))))

        st_rel = to_rel(t_s)
        en_rel = max(st_rel + 0.08, to_rel(t_e))
        if idx + 1 < n_mel:
            next_st_rel = to_rel(merged[idx + 1][0])
            next_pitch = clamp_piano_pitch(int(round(merged[idx + 1][2])) + best_shift)
            while next_pitch < 58:
                next_pitch += 12
            while next_pitch > 92:
                next_pitch -= 12
            if next_pitch == soprano_pitch:
                # Repeated pitch MUST leave >=25 ms re-attack gap (no truncated ghost re-triggers).
                en_rel = min(en_rel, max(st_rel + 0.05, next_st_rel - 0.025))
            elif next_st_rel - en_rel <= 0.12:
                en_rel = max(en_rel, next_st_rel + 0.028)

        melody_notes.append(
            NoteEvent(pitch=soprano_pitch, start=st_rel, end=en_rel, velocity=vel, hand="RH")
        )

        # Soft lower-octave doubling during peak-energy climax bars
        dur = en_rel - st_rel
        if bar_idx in peak_bars and soprano_pitch >= 74 and (dur >= 0.24 or soprano_pitch >= 80):
            low_oct = soprano_pitch - 12
            if 21 <= low_oct < soprano_pitch and (soprano_pitch - low_oct) <= 12:
                dbl_vel = int(round(max(86.0, min(96.0, vel - 24.0))))
                climax_doubles.append(
                    NoteEvent(pitch=low_oct, start=st_rel, end=en_rel, velocity=dbl_vel, hand="RH")
                )

    in_key = sum(1 for m in melody_notes if m.pitch % 12 in key_est.diatonic_pcs)
    v_pitches = [m.pitch for m in melody_notes]
    v_vels = [m.velocity for m in melody_notes]
    stats: dict[str, object] = {
        "melody_notes": len(melody_notes),
        "climax_doubles": len(climax_doubles),
        "octave_shift_st": best_shift,
        "rms_gate": round(rms_gate, 4),
        "stft_oct_fixes": stft_oct_fixes,
        "ctx_oct_fixes": ctx_oct_fixes,
        "melody_pitch_min": min(v_pitches),
        "melody_pitch_max": max(v_pitches),
        "melody_pitch_p50": round(float(np.percentile(v_pitches, 50)), 1),
        "melody_in_key_pct": round(100.0 * in_key / max(1, len(melody_notes)), 1),
        "melody_vel_min": min(v_vels),
        "melody_vel_max": max(v_vels),
        "melody_vel_mean": round(float(np.mean(v_vels)), 1),
    }
    return melody_notes, climax_doubles, stats


def _benchmark_pop2piano_composers(
    full_wav: Path,
    backing_wav: Path,
    beats: np.ndarray,
    tempo_bpm: float,
    key_est: KeyEstimate,
    t_slice_start: float,
    t_slice_end: float,
    composers: tuple[str, ...],
    out_dir: Path,
    device: str,
) -> tuple[Path, str, list[dict[str, object]]]:
    """Run Pop2Piano once across candidate composers and select best key+chroma+density fit."""
    import torch
    from transformers import Pop2PianoForConditionalGeneration, Pop2PianoTokenizer

    from piano_cover.audio.pop2piano import EssentiaFreePop2PianoExtractor

    out_dir.mkdir(parents=True, exist_ok=True)
    # Double-time beat grid on slow ballads yields richer R&B/pop accompaniment density
    beat_grid = (
        np.sort(np.concatenate([beats, 0.5 * (beats[:-1] + beats[1:])]))
        if tempo_bpm < 92.0 and len(beats) >= 2
        else beats
    )

    extractor = EssentiaFreePop2PianoExtractor()
    wav, _sr = librosa.load(str(full_wav), sr=extractor.sampling_rate, mono=True)
    beatsteps = extractor.interpolate_beat_times(beat_times=beat_grid, steps_per_beat=2, n_extend=1)
    s0 = max(0, int(beatsteps[0] * extractor.sampling_rate))
    s1 = min(
        len(wav),
        max(s0 + extractor.window_size, int(beatsteps[-1] * extractor.sampling_rate)),
    )
    padded, ext = extractor._preprocess_mel(wav[s0:s1], beatsteps - beatsteps[0])
    mel = extractor._mel_spectrogram_batch(padded)
    log_mel = np.log(np.clip(mel, 1e-6, None)).astype(np.float32)
    features = {
        "input_features": torch.from_numpy(np.transpose(log_mel, (0, 2, 1))),
        "beatsteps": torch.from_numpy(beatsteps.reshape(1, -1)),
        "extrapolated_beatstep": torch.from_numpy(ext.reshape(1, -1)),
    }

    # Reference backing chroma vector on target slice
    y_back, sr_b = librosa.load(str(backing_wav), sr=22050, mono=True)
    i0 = max(0, int(t_slice_start * sr_b))
    i1 = min(len(y_back), int(t_slice_end * sr_b))
    ref_chroma = np.mean(librosa.feature.chroma_cqt(y=y_back[i0:i1], sr=sr_b), axis=1)
    ref_norm = float(np.linalg.norm(ref_chroma)) or 1.0
    ref_chroma = ref_chroma / ref_norm

    tokenizer = Pop2PianoTokenizer.from_pretrained("sweetcocoa/pop2piano")
    model = (
        Pop2PianoForConditionalGeneration.from_pretrained("sweetcocoa/pop2piano").to(device).eval()
    )

    slice_dur = max(1.0, t_slice_end - t_slice_start)
    best_path: Path | None = None
    first_path: Path | None = None
    best_comp = composers[0]
    best_score = -1e9
    report: list[dict[str, object]] = []

    try:
        input_features_dev = features["input_features"].to(device)
        for comp in composers:
            mid_path = out_dir / f"p2p_{comp}.mid"
            with torch.inference_mode():
                ids = model.generate(
                    input_features=input_features_dev,
                    composer=comp,
                )
            decoded = tokenizer.batch_decode(token_ids=ids.cpu(), feature_extractor_output=features)
            pm: pretty_midi.PrettyMIDI = decoded["pretty_midi_objects"][0]
            pm.write(str(mid_path))
            if first_path is None:
                first_path = mid_path

            notes = [
                n
                for inst in pm.instruments
                if not inst.is_drum
                for n in inst.notes
                if t_slice_start <= n.start < t_slice_end
            ]
            if not notes:
                report.append({"composer": comp, "notes": 0, "score": 0.0})
                continue

            diatonic_fit = sum(1 for n in notes if (n.pitch % 12) in key_est.diatonic_pcs) / float(
                len(notes)
            )
            pc_hist = np.zeros(12, dtype=np.float64)
            for n in notes:
                pc_hist[n.pitch % 12] += max(0.05, float(n.end - n.start))
            chroma_cos = float(np.dot(pc_hist / (np.linalg.norm(pc_hist) or 1.0), ref_chroma))
            density = len(notes) / slice_dur
            if 4.5 <= density <= 12.5:
                dens_sc = 1.0
            else:
                dist = min(abs(density - 4.5), abs(density - 12.5))
                dens_sc = max(0.0, 1.0 - dist / 10.0)
            bass_notes = [n for n in notes if n.pitch < 52]
            bass_fit = (
                sum(1 for n in bass_notes if (n.pitch % 12) in key_est.diatonic_pcs)
                / float(len(bass_notes))
                if bass_notes
                else 0.5
            )
            total_sc = 0.40 * diatonic_fit + 0.30 * chroma_cos + 0.15 * bass_fit + 0.15 * dens_sc
            report.append(
                {
                    "composer": comp,
                    "notes": len(notes),
                    "nps": round(density, 2),
                    "key_fit": round(diatonic_fit, 3),
                    "chroma_cos": round(chroma_cos, 3),
                    "score": round(total_sc, 4),
                }
            )
            if total_sc > best_score:
                best_score = total_sc
                best_path = mid_path
                best_comp = comp
    finally:
        del model
        _release_gpu_memory()

    if best_path is None:
        if first_path is not None and first_path.is_file():
            best_path = first_path
            best_comp = composers[0]
        else:
            raise RuntimeError("Pop2Piano produced no valid MIDI across candidate composers.")
    print(f"[INFO] Pop2Piano benchmark winner: {best_comp} ({json.dumps(report)})")
    return best_path, best_comp, report


def _dominant_bass_pc_map(
    bass_wav: Path,
    chords_abs: list[ChordEvent],
) -> list[ChordEvent]:
    """Refine chord bass pitch classes using isolated `demucs` `bass.wav` stem energy."""
    if not chords_abs or not bass_wav.exists():
        return chords_abs
    y_b, sr_b = librosa.load(str(bass_wav), sr=22050, mono=True)
    refined: list[ChordEvent] = []
    for c in chords_abs:
        i0 = max(0, int(c.start * sr_b))
        i1 = min(len(y_b), int(c.end * sr_b))
        if i1 - i0 < sr_b // 4:
            refined.append(c)
            continue
        seg = y_b[i0:i1]
        if float(np.sqrt(np.mean(seg**2))) < 0.008:
            refined.append(c)
            continue
        ch = librosa.feature.chroma_cqt(y=seg, sr=sr_b, fmin=librosa.note_to_hz("C1"), n_octaves=3)
        bass_pc = int(np.argmax(np.mean(ch, axis=1)))
        refined.append(c.model_copy(update={"bass_pc": bass_pc}))
    return refined


def _build_rest_fills(
    melody_notes: list[NoteEvent],
    chord_events_rel: list[ChordEvent],
    key_est: KeyEstimate,
    total_end_rel: float,
) -> tuple[list[NoteEvent], list[NoteEvent]]:
    """Insert delicate arpeggiated turnaround fills strictly inside verified vocal rests."""
    if len(melody_notes) < 2:
        return [], []
    ordered_m = sorted(melody_notes, key=lambda n: n.start)
    gaps: list[tuple[float, float, float]] = []
    for a, b in zip(ordered_m[:-1], ordered_m[1:], strict=True):
        gap_s = a.end + 0.035
        gap_e = b.start - 0.055
        if gap_e - gap_s >= 0.65 and gap_e < total_end_rel - 0.5:
            gaps.append((gap_e - gap_s, gap_s, gap_e))
    # Pick up to 4 spacious gaps distributed cleanly
    gaps.sort(key=lambda g: g[0], reverse=True)
    chosen = sorted(gaps[:4], key=lambda g: g[1])

    fill_rh: list[NoteEvent] = []
    fill_lh: list[NoteEvent] = []
    for _dur, g0, g1 in chosen:
        # Find local chord root
        root_pc = key_est.tonic_pc
        is_min = key_est.is_minor
        for c in chord_events_rel:
            if c.start <= g0 < c.end:
                root_pc = c.root_pc
                is_min = c.quality in ("min", "m7", "dim")
                break
        intervals = (0, 3, 7, 10, 14, 15, 19) if is_min else (0, 4, 7, 11, 14, 16, 19)
        base = 60 + root_pc
        if base > 67:
            base -= 12
        n_notes = 6 if (g1 - g0) >= 0.9 else 4
        pitches = [clamp_piano_pitch(base + iv) for iv in intervals[:n_notes]]
        step = (g1 - g0) / float(len(pitches))
        for idx, p_midi in enumerate(pitches):
            u = idx / float(max(1, len(pitches) - 1))
            vel = int(round(44.0 + 18.0 * u))
            st = g0 + idx * step
            en = min(g1 + 0.01, st + max(0.14, step * 1.85))
            ev = NoteEvent(pitch=p_midi, start=st, end=en, velocity=vel, hand="RH")
            if p_midi >= 60:
                fill_rh.append(ev)
            else:
                fill_lh.append(ev.model_copy(update={"hand": "LH"}))
    return fill_rh, fill_lh


def _build_locked_vocal_arrangement(
    full_wav: Path,
    title: str,
    artist: str,
    source_url: str,
    max_duration_sec: float,
    work_dir: Path,
    device: str,
    blueprint_path: Path | None = None,
    cleanup_patch_path: Path | None = None,
    neural_express: bool = False,
    on_stage: Callable[[str], None] | None = None,
) -> tuple[
    PianoArrangement,
    list[NoteEvent],
    list[NoteEvent],
    list[NoteEvent],
    set[tuple[int, int]],
    set[tuple[int, int]],
    dict[str, object],
]:
    """3-stage RoFormer + SwiftF0/torchfcpe locked-vocal composer + KTH expression."""
    from piano_cover.arrange.composer import compose_vocal_piano_arrangement, detect_vocal_phrases
    from piano_cover.arrange.express import apply_kth_expression
    from piano_cover.audio.chords import estimate_chords
    from piano_cover.audio.stems import refine_lead_vocal_stem, separate_vocals_stage1
    from piano_cover.audio.transcribe import transcribe_vocal_lead_sheet
    from piano_cover.models import VocalLeadSheet

    if on_stage:
        on_stage("Separating vocals & instrumental (Stage 1 BS-RoFormer)…")
    stems_dir = work_dir / "roformer_stems"
    stage1_vocals, stage1_inst = separate_vocals_stage1(full_wav, stems_dir)
    inst_path = stage1_inst or full_wav
    if not stage1_vocals.is_file():
        raise RuntimeError("Stage 1 BS-RoFormer did not produce a vocal stem.")

    if on_stage:
        on_stage("Tracking beats, chords & highlight window…")
    tempo_bpm, beats, downbeats, bpb = _track_beats_and_meter(inst_path, device)
    _s_bar, _e_bar, t_slice_start, t_slice_end = _select_highlight_bars(
        downbeats, stage1_vocals, full_wav, max_duration_sec
    )
    slice_dur_sec = max(1.0, t_slice_end - t_slice_start)

    stage1_voc_slice = work_dir / "roformer_stage1_voc_slice.wav"
    inst_slice = work_dir / "roformer_inst_slice.wav"
    for src_p, dst_p in ((stage1_vocals, stage1_voc_slice), (inst_path, inst_slice)):
        wav_data, sr_w = sf.read(str(src_p), dtype="float32", always_2d=True)
        i0 = max(0, int(round(t_slice_start * sr_w)))
        i1 = min(len(wav_data), int(round(t_slice_end * sr_w)))
        sf.write(str(dst_p), wav_data[i0:i1], sr_w, subtype="PCM_16")

    # Run Stage 2 Karaoke + Stage 3 De-Reverb ONLY on the highlight slice (~2.5-4x faster!).
    if on_stage:
        on_stage("Tracking highlight window & isolating bone-dry lead vocal…")
    _lead_slice, dry_slice, _back_slice, _rev_slice = refine_lead_vocal_stem(
        stage1_voc_slice,
        stems_dir / "slice_refine",
        use_karaoke=True,
        use_dereverb=True,
    )

    beats_rel = beats[(beats >= t_slice_start - 0.1) & (beats <= t_slice_end + 0.1)] - t_slice_start
    beats_rel_list = beats_rel.tolist() if hasattr(beats_rel, "tolist") else list(beats_rel)
    y_inst, sr_i = librosa.load(str(inst_slice), sr=22050, mono=True)
    chords = estimate_chords(y_inst, sr_i, beats_rel)
    key_est = _detect_key_ks(y_inst, sr_i)

    lyrics_words: list[dict[str, object]] = []
    try:
        from piano_cover.audio.lyrics import extract_timed_lyrics

        if on_stage:
            on_stage("Aligning timed lyric syllable anchors…")
        lyrics_words = extract_timed_lyrics(dry_slice, device=device)
    except Exception:
        lyrics_words = []

    if on_stage:
        on_stage("Transcribing locked vocal melody (SwiftF0 / torchfcpe)…")
    vocal_notes, vocal_stats = transcribe_vocal_lead_sheet(
        dry_slice,
        beat_times=beats_rel,
        tempo_bpm=tempo_bpm,
        key_signature=key_est.key_signature,
        lyrics_words=lyrics_words or None,
    )

    # Rescue sparse/collapsed live vocals by checking Stage 1 vocals before giving up.
    if (
        slice_dur_sec >= 25.0
        and (len(vocal_notes) < 12 or float(vocal_stats.get("voiced_pct", 0.0)) < 6.0)
        and dry_slice.resolve() != stage1_voc_slice.resolve()
    ):
        alt_notes, alt_stats = transcribe_vocal_lead_sheet(
            stage1_voc_slice,
            beat_times=beats_rel,
            tempo_bpm=tempo_bpm,
            key_signature=key_est.key_signature,
            lyrics_words=lyrics_words or None,
        )
        if len(alt_notes) > len(vocal_notes) + 4:
            print(
                f"[INFO] Stage 1 vocal stem rescued sparse lead ({len(vocal_notes)} -> "
                f"{len(alt_notes)} notes)."
            )
            vocal_notes, vocal_stats = alt_notes, alt_stats

    if not vocal_notes or (slice_dur_sec >= 25.0 and len(vocal_notes) < 8):
        raise RuntimeError(
            f"Vocal lead transcription too sparse ({len(vocal_notes)} notes over "
            f"{slice_dur_sec:.1f}s); track may be instrumental."
        )

    cleanup_stats: dict[str, object] = {}
    if cleanup_patch_path and cleanup_patch_path.is_file():
        from piano_cover.arrange.gemini_composer import (
            apply_vocal_cleanup_patch,
            parse_vocal_cleanup_patch,
        )

        patch = parse_vocal_cleanup_patch(cleanup_patch_path)
        vocal_notes, cleanup_stats = apply_vocal_cleanup_patch(vocal_notes, patch)

    blueprint = None
    if blueprint_path and blueprint_path.is_file():
        from piano_cover.arrange.gemini_composer import parse_arrangement_blueprint

        blueprint = parse_arrangement_blueprint(blueprint_path)

    ts_str = f"{bpb}/4"
    phrases = detect_vocal_phrases(vocal_notes, tempo_bpm, ts_str, beat_times=beats_rel_list)
    lead_sheet = VocalLeadSheet(
        metadata=SongMetadata(
            title=title,
            artist=artist,
            source=source_url or str(full_wav),
            duration_sec=round(max(0.0, t_slice_end - t_slice_start), 2),
        ),
        tempo_bpm=round(float(tempo_bpm), 2),
        time_signature=ts_str,
        key_signature=key_est.key_signature,
        beat_times=beats_rel_list,
        vocal_notes=vocal_notes,
        chords=chords,
        phrases=phrases,
    )

    if on_stage:
        on_stage("Composing melody-aware piano arrangement & KTH expression…")
    raw_arr, comp_stats = compose_vocal_piano_arrangement(
        lead_sheet,
        style=ArrangementStyle.BALLAD,
        difficulty=Difficulty.ADVANCED,
        blueprint=blueprint,
    )
    arr, expr_stats = apply_kth_expression(
        raw_arr,
        phrases=phrases,
        blueprint=blueprint,
        beat_times=beats_rel_list,
    )
    neural_stats: dict[str, object] = {}
    if neural_express:
        from piano_cover.arrange.neural_express import apply_symupe_pianoflow

        if on_stage:
            on_stage("Blending SyMuPe/PianoFlow-base expressive nuances…")
        arr, neural_stats = apply_symupe_pianoflow(arr, device=device)

    # Ensure a clean 0.35 s lead-in before the first attack for audio & video anticipation.
    first_t = min((n.start for n in (*arr.rh_notes, *arr.lh_notes)), default=0.35)
    if first_t < 0.35:
        pad_s = 0.35 - first_t
        arr = arr.model_copy(
            update={
                "rh_notes": [
                    n.model_copy(update={"start": n.start + pad_s, "end": n.end + pad_s})
                    for n in arr.rh_notes
                ],
                "lh_notes": [
                    n.model_copy(update={"start": n.start + pad_s, "end": n.end + pad_s})
                    for n in arr.lh_notes
                ],
                "chords": [
                    c.model_copy(update={"start": c.start + pad_s, "end": c.end + pad_s})
                    for c in arr.chords
                ],
                "pedal_events": [
                    p.model_copy(update={"start": p.start + pad_s, "end": p.end + pad_s})
                    for p in arr.pedal_events
                ],
                "soft_pedal_events": [
                    p.model_copy(update={"start": p.start + pad_s, "end": p.end + pad_s})
                    for p in arr.soft_pedal_events
                ],
            }
        )

    assert all(21 <= n.pitch <= 108 for n in (*arr.rh_notes, *arr.lh_notes)), (
        "Out-of-range pitch emitted in locked-vocal arrangement!"
    )
    max_rh_span = max(
        (
            max(n.pitch for n in c) - min(n.pitch for n in c)
            for c in group_onset_clusters(arr.rh_notes)
        ),
        default=0,
    )
    max_lh_span = max(
        (
            max(n.pitch for n in c) - min(n.pitch for n in c)
            for c in group_onset_clusters(arr.lh_notes)
        ),
        default=0,
    )
    assert max_rh_span <= 12 and max_lh_span <= 12, (
        f"Locked-vocal span violated: RH={max_rh_span}, LH={max_lh_span}"
    )

    mel_stem = [n for n in arr.rh_notes if n.voice == "vocal_lead"]
    acc_stem = [*arr.lh_notes, *[n for n in arr.rh_notes if n.voice != "vocal_lead"]]
    lead_only = list(mel_stem)
    mel_keys = {(int(round(n.start * 1000)), n.pitch) for n in mel_stem}
    dbl_keys: set[tuple[int, int]] = set()
    arr_stats: dict[str, object] = {
        "vocal_engine": "roformer_locked_composer",
        "lyrics_anchors": len(lyrics_words),
        "vocal_stats": vocal_stats,
        "cleanup_stats": cleanup_stats,
        "composer_stats": comp_stats,
        "expression_stats": expr_stats,
        "neural_express_stats": neural_stats,
        "max_rh_span": max_rh_span,
        "max_lh_span": max_lh_span,
        "vocal_clearance_eq_pct": comp_stats.get("vocal_clearance_3st_pct", 100.0),
    }
    return arr, mel_stem, acc_stem, lead_only, mel_keys, dbl_keys, arr_stats


def _build_vocal_cover_arrangement(
    full_wav: Path,
    vocals_wav: Path,
    bass_wav: Path,
    backing_wav: Path,
    req: RequestSpec,
    title: str,
    artist: str,
    source_url: str,
    composers: tuple[str, ...],
    max_duration_sec: float,
    work_dir: Path,
    device: str,
    on_stage: Callable[[str], None] | None = None,
) -> tuple[
    PianoArrangement,
    list[NoteEvent],
    list[NoteEvent],
    list[NoteEvent],
    set[tuple[int, int]],
    set[tuple[int, int]],
    dict[str, object],
]:
    """Generalized RTX 5090 vocal-forward Pop2Piano + torchfcpe arrangement for ANY song."""
    if on_stage:
        on_stage("Tracking beats & extracting vocal melody…")
    tempo_bpm, beats, downbeats, bpb = _track_beats_and_meter(full_wav, device)
    s_bar, e_bar, t_slice_start, t_slice_end = _select_highlight_bars(
        downbeats, vocals_wav, full_wav, max_duration_sec
    )
    lead_in_sec = 0.35

    def to_rel(t_abs: float) -> float:
        return max(0.0, (t_abs - t_slice_start) + lead_in_sec)

    # Key detection on harmonic backing stem within target slice
    y_back, sr_b = librosa.load(str(backing_wav), sr=22050, mono=True)
    b0 = max(0, int(t_slice_start * sr_b))
    b1 = min(len(y_back), int(t_slice_end * sr_b))
    key_est = _detect_key_ks(y_back[b0:b1], sr_b)
    print(
        f"[INFO] Detected tempo={tempo_bpm:.1f} BPM, meter={bpb}/4, key={key_est.key_signature} "
        f"(conf={key_est.confidence}), slice={t_slice_start:.1f}..{t_slice_end:.1f}s "
        f"(bars {s_bar}..{e_bar})"
    )

    # Estimate chords from backing stem & refine bass roots with `bass.wav`
    slice_beats = beats[(beats >= t_slice_start) & (beats <= t_slice_end)] - t_slice_start
    raw_chords = estimate_chords(y_back[b0:b1], sr_b, slice_beats)
    chords_abs = [
        c.model_copy(
            update={
                "start": c.start + t_slice_start,
                "end": min(t_slice_end, c.end + t_slice_start),
            }
        )
        for c in raw_chords
        if c.end > 0.1
    ]
    chords_abs = _dominant_bass_pc_map(bass_wav, chords_abs)
    chords_rel = [
        c.model_copy(update={"start": to_rel(c.start), "end": to_rel(c.end)}) for c in chords_abs
    ]

    # Identify peak-energy climax bars (top 35% of slice bars)
    y_mix, sr_mix = librosa.load(str(full_wav), sr=22050, mono=True)
    bar_rms: dict[int, float] = {}
    for bi in range(s_bar, min(e_bar, len(downbeats) - 1)):
        i0 = max(0, int(downbeats[bi] * sr_mix))
        i1 = min(len(y_mix), int(downbeats[bi + 1] * sr_mix))
        if i1 > i0:
            bar_rms[bi] = float(np.sqrt(np.mean(y_mix[i0:i1] ** 2)))
    peak_thresh = float(np.percentile(list(bar_rms.values()), 65)) if bar_rms else 0.0
    peak_bars = {bi for bi, val in bar_rms.items() if val >= peak_thresh}

    # Extract clean soprano vocal melody
    melody_notes, climax_doubles, mel_stats = _extract_clean_vocal_melody(
        vocals_wav=vocals_wav,
        downbeats=downbeats,
        key_est=key_est,
        chords_abs=chords_abs,
        t_slice_start=t_slice_start,
        t_slice_end=t_slice_end,
        lead_in_sec=lead_in_sec,
        peak_bars=peak_bars,
        device=device,
    )

    # Pop2Piano multi-composer benchmark
    if on_stage:
        on_stage("Generating piano arrangement (Pop2Piano)…")
    p2p_mid, best_comp, bench_report = _benchmark_pop2piano_composers(
        full_wav=full_wav,
        backing_wav=backing_wav,
        beats=beats,
        tempo_bpm=tempo_bpm,
        key_est=key_est,
        t_slice_start=t_slice_start,
        t_slice_end=t_slice_end,
        composers=composers,
        out_dir=work_dir / "pop2piano",
        device=device,
    )

    pm = pretty_midi.PrettyMIDI(str(p2p_mid))
    p2p_raw: list[NoteEvent] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if t_slice_start - 0.04 <= n.start < t_slice_end - 0.04:
                st = max(t_slice_start, float(n.start))
                en = min(t_slice_end + 0.05, max(st + 0.07, float(n.end)))
                p2p_raw.append(
                    NoteEvent(
                        pitch=clamp_piano_pitch(int(n.pitch)),
                        start=to_rel(st),
                        end=to_rel(en),
                        velocity=54,
                        hand="LH",
                    )
                )

    mix_rms = librosa.feature.rms(y=y_mix, frame_length=2048, hop_length=1024)[0]
    mix_times = librosa.frames_to_time(np.arange(len(mix_rms)), sr=sr_mix, hop_length=1024)
    s_mask = (mix_times >= t_slice_start) & (mix_times <= t_slice_end)
    rms_p10 = float(np.percentile(mix_rms[s_mask], 10)) if np.any(s_mask) else 0.01
    rms_p95 = float(np.percentile(mix_rms[s_mask], 95)) if np.any(s_mask) else 0.2
    slice_dur = max(1.0, t_slice_end - t_slice_start)
    rng = np.random.default_rng(20261215)

    def energy_norm(t_abs: float) -> float:
        idx = max(0, min(len(mix_rms) - 1, int(np.searchsorted(mix_times, t_abs))))
        return max(0.0, min(1.0, (float(mix_rms[idx]) - rms_p10) / max(1e-5, rms_p95 - rms_p10)))

    # Shape Pop2Piano into hushed lush backing (body 38–68, bass <= 74)
    lh_raw: list[NoteEvent] = []
    for cluster in group_onset_clusters(p2p_raw, tolerance_sec=0.032):
        uniq_map: dict[int, NoteEvent] = {}
        for n in cluster:
            prev = uniq_map.get(n.pitch)
            if prev is None or n.end > prev.end:
                uniq_map[n.pitch] = n
        ordered = sorted(uniq_map.values(), key=lambda n: n.pitch)
        t_abs = t_slice_start + (ordered[0].start - lead_in_sec)
        u = max(0.0, min(1.0, (t_abs - t_slice_start) / slice_dur))
        bar_f = _bar_position(t_abs, downbeats)
        bar_phase = bar_f - math.floor(bar_f)
        base_vel = 48.0 + 10.0 * math.sin(math.pi * u) + 4.0 * (energy_norm(t_abs) - 0.5)
        metric = 2.0 if bar_phase < 0.08 else (1.0 if abs(bar_phase - 0.5) < 0.06 else -1.0)
        for idx, n in enumerate(ordered):
            if idx == 0 and n.pitch < 52:
                vel = int(
                    round(max(46.0, min(74.0, base_vel + 10.0 + metric + rng.normal(0.0, 1.5))))
                )
            else:
                layer = -2.0 if n.pitch >= 60 else 0.0
                vel = int(
                    round(max(38.0, min(66.0, base_vel + layer + metric + rng.normal(0.0, 1.8))))
                )
            lh_raw.append(n.model_copy(update={"velocity": vel, "hand": "LH"}))

    # Anchor verified bass roots, climax sub-bass octaves, and Neo-Soul LH motion
    beat_sec = 60.0 / max(25.0, tempo_bpm)
    for c in chords_rel:
        seg_dur = c.end - c.start
        bass_pc = c.bass_pc if c.bass_pc is not None else c.root_pc
        bass_p = clamp_piano_pitch(12 * 3 + bass_pc)  # C2..B2 range
        if bass_p >= 48:
            bass_p -= 12
        has_root = any(
            abs(n.start - c.start) <= 0.24 and n.pitch <= 53 and (n.pitch % 12) == bass_pc
            for n in lh_raw
        )
        if not has_root:
            lh_raw.append(
                NoteEvent(
                    pitch=bass_p,
                    start=c.start,
                    end=max(c.start + 0.35, c.end - 0.08),
                    velocity=62,
                    hand="LH",
                )
            )
        t_abs = t_slice_start + (c.start - lead_in_sec)
        bar_idx = int(math.floor(_bar_position(t_abs, downbeats)))
        if bar_idx in peak_bars and bass_p - 12 >= 21:
            lh_raw.append(
                NoteEvent(
                    pitch=bass_p - 12,
                    start=c.start,
                    end=min(c.end - 0.08, c.start + min(seg_dur * 0.88, beat_sec * 3.0)),
                    velocity=66,
                    hand="LH",
                )
            )
        if seg_dur >= beat_sec * 2.5 and not any(
            abs(n.start - (c.start + beat_sec * 1.5)) < 0.10 for n in lh_raw
        ):
            lh_raw.append(
                NoteEvent(
                    pitch=clamp_piano_pitch(bass_p + 7),
                    start=c.start + beat_sec * 1.5,
                    end=min(c.end - 0.06, c.start + beat_sec * 2.6),
                    velocity=46,
                    hand="LH",
                )
            )

    # Strict vocal-forward masking window (`>= 3 st` below active vocal pitch)
    lh_masked, mask_stats = _apply_vocal_masking_window(lh_raw, melody_notes, min_gap_semitones=3)
    lh_notes = _pedal_roll_lh_clusters(lh_masked, max_span=12)

    # Delicate rest-only harp fills
    coda_t0 = to_rel(t_slice_end) + 0.10
    fill_rh, fill_lh = _build_rest_fills(melody_notes, chords_rel, key_est, coda_t0)

    # Rolled tonic maj9 / m9 coda chord dissolving softly into silence
    t_pc = key_est.tonic_pc
    coda_lh_iv = (0, 7, 14, 15 if key_est.is_minor else 16)
    coda_rh_iv = (10, 15, 19, 22, 26, 27, 31) if key_est.is_minor else (11, 16, 19, 23, 26, 28, 31)
    lh_base = 12 * 3 + t_pc
    if lh_base >= 46:
        lh_base -= 12
    coda_lh = [
        NoteEvent(
            pitch=clamp_piano_pitch(lh_base + iv),
            start=coda_t0 + i * 0.20,
            end=coda_t0 + 4.1,
            velocity=48 - i * 3,
            hand="LH",
        )
        for i, iv in enumerate(coda_lh_iv)
    ]
    rh_base = 12 * 4 + t_pc
    if rh_base >= 68:
        rh_base -= 12
    coda_rh = [
        NoteEvent(
            pitch=clamp_piano_pitch(rh_base + iv),
            start=coda_t0 + 0.72 + i * 0.18,
            end=coda_t0 + 4.1,
            velocity=52 - i * 3,
            hand="RH",
        )
        for i, iv in enumerate(coda_rh_iv)
    ]

    rh_all = sorted(
        [*melody_notes, *climax_doubles, *fill_rh, *coda_rh],
        key=lambda n: (n.start, n.pitch),
    )
    rh = enforce_hand_span(rh_all, max_span=12, keep_top=True)
    lh = _pedal_roll_lh_clusters([*lh_notes, *fill_lh, *coda_lh], max_span=12)

    melody_keys = {_note_key(n) for n in melody_notes}
    double_keys = {_note_key(n) for n in climax_doubles}
    melody_stem = [n for n in rh if _note_key(n) in melody_keys or _note_key(n) in double_keys]
    accomp_stem = [
        *lh,
        *[n for n in rh if _note_key(n) not in melody_keys and _note_key(n) not in double_keys],
    ]
    lead_only = [n for n in rh if _note_key(n) in melody_keys]

    # If song was purely instrumental (< 8 vocal notes), split Pop2Piano properly across RH & LH
    # instead of dumping all accompaniment notes into LH and leaving RH with only the coda.
    if len(lead_only) < 8:
        inst_rh_raw, inst_lh_raw = split_hands(p2p_raw, split_pitch=60, hysteresis=4)
        inst_rh_voiced: list[NoteEvent] = []
        lead_only = []
        lead_keys_fb: set[tuple[int, int]] = set()
        for cl in group_onset_clusters(inst_rh_raw, tolerance_sec=0.032):
            ordered_cl = sorted(cl, key=lambda n: n.pitch)
            top = ordered_cl[-1].model_copy(
                update={"velocity": 94, "hand": "RH", "voice": "vocal_lead"}
            )
            inst_rh_voiced.append(top)
            lead_only.append(top)
            lead_keys_fb.add(_note_key(top))
            for inner in ordered_cl[:-1]:
                inst_rh_voiced.append(
                    inner.model_copy(update={"velocity": 62, "hand": "RH", "voice": "rh_harmony"})
                )
        inst_lh_voiced = [
            n.model_copy(
                update={
                    "velocity": 66 if n.pitch < 48 else 54,
                    "hand": "LH",
                    "voice": "lh_bass" if n.pitch < 48 else "lh_accomp",
                }
            )
            for n in inst_lh_raw
        ]
        rh = _dedupe_same_pitch_overlaps(
            enforce_hand_span([*inst_rh_voiced, *coda_rh], max_span=12, keep_top=True),
            min_gap_sec=0.025,
        )
        lh = _dedupe_same_pitch_overlaps(
            _pedal_roll_lh_clusters([*inst_lh_voiced, *coda_lh], max_span=12),
            min_gap_sec=0.025,
        )
        melody_keys = lead_keys_fb
        melody_stem = [n for n in rh if n.voice == "vocal_lead" or _note_key(n) in melody_keys]
        lead_only = list(melody_stem)
        accomp_stem = [*lh, *[n for n in rh if n not in melody_stem]]

    pedals = _build_default_pedals(chords_rel, coda_t0, tempo_bpm, bpb)
    pedals.append(PedalEvent(start=coda_t0 + 0.02, end=coda_t0 + 4.05, value=120))

    all_notes = [*rh, *lh]
    assert all(21 <= n.pitch <= 108 for n in all_notes), "Out-of-range pitch emitted!"
    max_rh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(rh)),
        default=0,
    )
    max_lh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(lh)),
        default=0,
    )
    assert max_rh_span <= 12 and max_lh_span <= 12, (
        f"Span violated: RH={max_rh_span}, LH={max_lh_span}"
    )

    pct_eq, pct_3st, v_frames = _measure_vocal_clearance(lead_only, accomp_stem)
    acc_vels = [n.velocity for n in accomp_stem] or [50]
    lead_vels = [n.velocity for n in lead_only] or [108]
    stats: dict[str, object] = {
        **mel_stats,
        "composer": best_comp,
        "composer_bench": bench_report,
        "raw_p2p_notes": len(p2p_raw),
        "final_notes": len(all_notes),
        "rh_notes": len(rh),
        "lh_notes": len(lh),
        "fill_notes": len(fill_rh) + len(fill_lh),
        "pedal_events": len(pedals),
        "max_rh_span": max_rh_span,
        "max_lh_span": max_lh_span,
        "accomp_vel_min": min(acc_vels),
        "accomp_vel_max": max(acc_vels),
        "velocity_gap_mean": round(float(np.mean(lead_vels) - np.mean(acc_vels)), 1),
        "masking_fixes": mask_stats,
        "vocal_clearance_eq_pct": round(pct_eq, 2),
        "vocal_clearance_3st_pct": round(pct_3st, 2),
        "vocal_check_frames": v_frames,
    }
    arr = PianoArrangement(
        metadata=SongMetadata(
            title=title,
            artist=f"{artist} (Vocal-Forward Piano Cover)",
            source=source_url,
        ),
        tempo_bpm=round(tempo_bpm, 1),
        time_signature=f"{bpb}/4",
        key_signature=key_est.key_signature,
        rh_notes=rh,
        lh_notes=lh,
        chords=chords_rel,
        pedal_events=pedals,
    )
    return arr, melody_stem, accomp_stem, lead_only, melody_keys, double_keys, stats


def _build_transkun_arrangement(
    full_wav: Path,
    title: str,
    artist: str,
    source_url: str,
    max_duration_sec: float,
    work_dir: Path,
    device: str,
) -> tuple[
    PianoArrangement,
    list[NoteEvent],
    list[NoteEvent],
    list[NoteEvent],
    set[tuple[int, int]],
    set[tuple[int, int]],
    dict[str, object],
]:
    """Transcribe a solo piano recording via `transkun` v2 preserving 99%+ of dynamics."""
    data, sr = sf.read(str(full_wav), dtype="float32", always_2d=True)
    # Trim leading near-silence (e.g. YouTube title cards) beyond 0.3s.
    silence_thr = 10.0 ** (-45.0 / 20.0)
    peak_env = np.max(np.abs(data), axis=1)
    active = np.flatnonzero(peak_env >= silence_thr)
    if len(active) > 0 and active[0] > int(0.3 * sr):
        start_idx = max(0, int(active[0]) - int(0.15 * sr))
        data = data[start_idx:]
    cap_samples = min(len(data), int(max(20.0, max_duration_sec - 2.0) * sr))
    clip = data[:cap_samples].copy()
    clip_dur = max(1.0, len(clip) / float(sr))
    fade = min(len(clip), int(1.2 * sr))
    if fade > 1:
        clip[-fade:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))))[
            :, None
        ]
    clip_wav = work_dir / "solo_piano_clip.wav"
    sf.write(str(clip_wav), clip, sr, subtype="PCM_16")

    mono = np.mean(clip, axis=1)
    key_est = _detect_key_ks(mono, sr)
    bpm, _b, _db, bpb = _track_beats_and_meter(clip_wav, device)

    mid_out = work_dir / "transkun_raw.mid"
    transcribe_solo_piano_transkun(clip_wav, mid_out, device=device)
    pm = pretty_midi.PrettyMIDI(str(mid_out))
    raw_notes = [
        NoteEvent(
            pitch=clamp_piano_pitch(int(n.pitch)),
            start=max(0.0, float(n.start)),
            end=max(float(n.start) + 0.04, float(n.end)),
            velocity=max(16, min(124, int(n.velocity))),
            hand="RH",
        )
        for inst in pm.instruments
        if not inst.is_drum
        for n in inst.notes
    ]
    if not raw_notes:
        raise RuntimeError("transkun produced zero notes.")
    first = min(n.start for n in raw_notes)
    # Always align first attack to a clean 0.35 s lead-in (matching sheet & vocal pipelines).
    delta = 0.35 - first
    shifted = [
        n.model_copy(
            update={
                "start": (st := max(0.0, n.start + delta)),
                "end": max(st + 0.04, n.end + delta),
            }
        )
        for n in raw_notes
    ]
    last_note_end = max(n.end for n in shifted)

    pedals: list[PedalEvent] = []
    for inst in pm.instruments:
        down_t: float | None = None
        last_v = 127
        for cc in sorted(inst.control_changes, key=lambda c: c.time):
            if cc.number != 64:
                continue
            t = max(0.0, float(cc.time) + delta)
            if cc.value >= 64 and down_t is None:
                down_t, last_v = t, int(cc.value)
            elif cc.value < 64 and down_t is not None and t > down_t + 0.04:
                pedals.append(PedalEvent(start=down_t, end=t, value=last_v))
                down_t = None
        # Close any trailing pedal still depressed at clip end so the final chord rings warmly.
        if down_t is not None and last_note_end > down_t + 0.08:
            pedals.append(PedalEvent(start=down_t, end=last_note_end + 0.15, value=last_v))
    pedals.sort(key=lambda p: p.start)

    rh_raw, lh_raw = split_hands(shifted, split_pitch=60, hysteresis=4)
    rh_spanned = _dedupe_same_pitch_overlaps(
        enforce_hand_span(rh_raw, max_span=12, keep_top=True), min_gap_sec=0.025
    )
    lh_spanned = _dedupe_same_pitch_overlaps(
        enforce_hand_span(lh_raw, max_span=12, keep_top=False), min_gap_sec=0.025
    )

    total_notes = len(rh_spanned) + len(lh_spanned)
    density = total_notes / clip_dur
    if total_notes < 60 or density < 1.2:
        raise RuntimeError(
            f"transkun transcription too sparse ({total_notes} notes, {density:.2f}/s); "
            "skipping solo piano result."
        )

    # Tag voice roles while preserving 100% of transkun's native pianist velocities/timings.
    lead_only: list[NoteEvent] = []
    melody_keys: set[tuple[int, int]] = set()
    rh: list[NoteEvent] = []
    for cl in group_onset_clusters(rh_spanned, tolerance_sec=0.032):
        ordered_cl = sorted(cl, key=lambda n: n.pitch)
        top = ordered_cl[-1].model_copy(update={"hand": "RH", "voice": "vocal_lead"})
        rh.append(top)
        lead_only.append(top)
        melody_keys.add(_note_key(top))
        for inner in ordered_cl[:-1]:
            rh.append(inner.model_copy(update={"hand": "RH", "voice": "rh_harmony"}))
    rh.sort(key=lambda n: (n.start, n.pitch))

    lh = [
        n.model_copy(update={"hand": "LH", "voice": "lh_bass" if n.pitch < 48 else "lh_accomp"})
        for n in lh_spanned
    ]
    accomp = [*lh, *[n for n in rh if n.voice != "vocal_lead"]]

    assert all(21 <= n.pitch <= 108 for n in (*rh, *lh)), "Out-of-range pitch emitted in transkun!"
    max_rh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(rh)),
        default=0,
    )
    max_lh_span = max(
        (max(n.pitch for n in c) - min(n.pitch for n in c) for c in group_onset_clusters(lh)),
        default=0,
    )
    assert max_rh_span <= 12 and max_lh_span <= 12, (
        f"Transkun span violated: RH={max_rh_span}, LH={max_lh_span}"
    )

    arr = PianoArrangement(
        metadata=SongMetadata(title=title, artist=f"{artist} (transkun v2)", source=source_url),
        tempo_bpm=round(float(bpm), 1),
        time_signature=f"{bpb}/4",
        key_signature=key_est.key_signature,
        rh_notes=rh,
        lh_notes=lh,
        chords=[],
        pedal_events=pedals,
    )
    stats: dict[str, object] = {
        "engine": "transkun_v2",
        "rh_notes": len(rh),
        "lh_notes": len(lh),
        "final_notes": len(rh) + len(lh),
        "pedal_events": len(pedals),
        "max_rh_span": max_rh_span,
        "max_lh_span": max_lh_span,
    }
    return arr, lead_only, accomp, lead_only, melody_keys, set(), stats


# ---------------------------------------------------------------------------
# Separate-stem acoustic piano rendering & dusk minimalist MP4 visualization
# ---------------------------------------------------------------------------


def _write_single_track_stem_midi(
    notes: list[NoteEvent],
    pedal_events: list[PedalEvent],
    tempo_bpm: float,
    time_signature: str,
    output_path: Path,
) -> Path:
    pm = pretty_midi.PrettyMIDI(initial_tempo=max(25.0, float(tempo_bpm)))
    try:
        num_s, den_s = time_signature.split("/", 1)
        num, den = int(num_s), int(den_s)
    except Exception:
        num, den = 4, 4
    pm.time_signature_changes.append(
        pretty_midi.TimeSignature(numerator=num, denominator=den, time=0.0)
    )
    inst = pretty_midi.Instrument(program=0, is_drum=False, name="Grand Piano")
    for n in notes:
        inst.notes.append(
            pretty_midi.Note(
                velocity=max(1, min(127, int(n.velocity))),
                pitch=int(n.pitch),
                start=float(n.start),
                end=float(max(n.start + 0.03, n.end)),
            )
        )
    for p in sorted(pedal_events, key=lambda x: x.start):
        inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=int(p.value), time=float(p.start))
        )
        inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=0, time=float(max(p.start + 0.05, p.end)))
        )
    pm.instruments.append(inst)
    pm.write(str(output_path))
    return output_path


def _biquad_high_shelf_sos(
    freq_hz: float, gain_db: float, sr: int, slope: float = 0.9
) -> np.ndarray:
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = (sin_w0 / 2.0) * math.sqrt((a_amp + 1.0 / a_amp) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha
    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_hall_reverb(
    audio: np.ndarray,
    sr: int,
    wet: float,
    rt60: float,
    lpf_hz: float,
    seed: int,
    early_scale: float = 1.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ir_len = int(sr * rt60)
    t = np.arange(ir_len, dtype=np.float32) / float(sr)
    decay = np.exp(-6.9078 * t / max(0.4, rt60))
    ir = np.zeros((ir_len, 2), dtype=np.float32)
    for delay_s, g_l, g_r in (
        (0.011 * early_scale, 0.30, 0.22),
        (0.019 * early_scale, 0.18, 0.28),
        (0.029 * early_scale, 0.22, 0.16),
        (0.043 * early_scale, 0.14, 0.19),
        (0.059 * early_scale, 0.10, 0.12),
    ):
        idx = int(delay_s * sr)
        if idx < ir_len:
            ir[idx, 0] += g_l
            ir[idx, 1] += g_r
    lp = butter(2, lpf_hz, btype="low", fs=sr, output="sos")
    for ch in range(2):
        noise = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.028
        ramp_n = min(ir_len, int(0.020 * sr))
        noise[:ramp_n] *= np.linspace(0.0, 1.0, ramp_n)
        ir[:, ch] += sosfilt(lp, noise).astype(np.float32)
    ir_norm = float(np.sqrt(np.mean(np.sum(ir**2, axis=0))))
    if ir_norm > 1e-6:
        ir /= ir_norm
    wet_sig = np.zeros_like(audio)
    for ch in range(2):
        wet_sig[:, ch] = fftconvolve(audio[:, ch], ir[:, ch], mode="full")[: len(audio)]
    return (1.0 - wet) * audio + wet * wet_sig


def _measure_true_peak_db(audio: np.ndarray) -> float:
    if audio.ndim == 1:
        audio = audio[:, None]
    os_peak = 0.0
    for ch in range(audio.shape[1]):
        up = resample_poly(audio[:, ch], 4, 1)
        os_peak = max(os_peak, float(np.max(np.abs(up))))
    return -120.0 if os_peak <= 1e-9 else 20.0 * math.log10(os_peak)


def _active_vocal_rms(audio: np.ndarray, sr: int, lead_notes: list[NoteEvent]) -> float:
    mask = np.zeros(len(audio), dtype=bool)
    for n in lead_notes:
        i0 = max(0, int(round(n.start * sr)))
        i1 = min(len(audio), int(round(n.end * sr)))
        if i1 > i0:
            mask[i0:i1] = True
    if not np.any(mask):
        return float(np.sqrt(np.mean(audio**2)))
    return float(np.sqrt(np.mean(audio[mask] ** 2)))


def _render_stems_and_master(
    melody_notes: list[NoteEvent],
    accomp_notes: list[NoteEvent],
    lead_only_notes: list[NoteEvent],
    pedal_events: list[PedalEvent],
    tempo_bpm: float,
    time_signature: str,
    target_lead_db: float,
    tmp_dir: Path,
    wav_out: Path,
) -> tuple[float, float, float, str, dict[str, float]]:
    """Render melody & accompaniment stems separately on MuseScoreGeneral SF3 for 3D depth."""
    mel_mid = tmp_dir / "melody_only.mid"
    acc_mid = tmp_dir / "accompaniment_only.mid"
    mel_wav = tmp_dir / "melody_dry.wav"
    acc_wav = tmp_dir / "accompaniment_dry.wav"

    _write_single_track_stem_midi(melody_notes, pedal_events, tempo_bpm, time_signature, mel_mid)
    _write_single_track_stem_midi(accomp_notes, pedal_events, tempo_bpm, time_signature, acc_mid)

    backend_label = "symusic (MuseScoreGeneral SF3)"
    try:
        render_midi_to_wav(mel_mid, mel_wav, sample_rate=SAMPLE_RATE, backend="symusic")
        render_midi_to_wav(acc_mid, acc_wav, sample_rate=SAMPLE_RATE, backend="symusic")
    except Exception as exc:
        print(f"[WARN] symusic failed ({exc}); falling back to additive piano synth.")
        backend_label = "additive (fallback)"
        render_midi_to_wav(mel_mid, mel_wav, sample_rate=SAMPLE_RATE, backend="additive")
        render_midi_to_wav(acc_mid, acc_wav, sample_rate=SAMPLE_RATE, backend="additive")

    mel_data, sr = sf.read(str(mel_wav), dtype="float32", always_2d=True)
    acc_data, _ = sf.read(str(acc_wav), dtype="float32", always_2d=True)
    if mel_data.shape[1] == 1:
        mel_data = np.repeat(mel_data, 2, axis=1)
    if acc_data.shape[1] == 1:
        acc_data = np.repeat(acc_data, 2, axis=1)

    tail_pad = int(sr * 2.2)
    total_len = max(len(mel_data), len(acc_data)) + tail_pad
    mel_pad = np.zeros((total_len, 2), dtype=np.float32)
    acc_pad = np.zeros((total_len, 2), dtype=np.float32)
    mel_pad[: len(mel_data)] = mel_data - np.mean(mel_data, axis=0, keepdims=True)
    acc_pad[: len(acc_data)] = acc_data - np.mean(acc_data, axis=0, keepdims=True)

    energy = np.maximum(np.max(np.abs(mel_pad), axis=1), np.max(np.abs(acc_pad), axis=1))
    active_idx = np.flatnonzero(energy > 1e-4)
    if len(active_idx) > 0:
        keep_end = min(total_len, int(active_idx[-1]) + int(sr * 1.8))
        mel_pad = mel_pad[:keep_end]
        acc_pad = acc_pad[:keep_end]

    # Melody EQ: 120 Hz HPF + +2.8 dB @ 3.0 kHz high-shelf
    mel_hp = butter(2, 120.0, btype="high", fs=sr, output="sos")
    mel_shelf = _biquad_high_shelf_sos(3000.0, 2.8, sr)
    for ch in range(2):
        mel_pad[:, ch] = sosfilt(mel_shelf, sosfilt(mel_hp, mel_pad[:, ch])).astype(np.float32)

    # Accompaniment EQ: -1.5 dB @ 3.2 kHz high-shelf
    acc_shelf = _biquad_high_shelf_sos(3200.0, -1.5, sr)
    for ch in range(2):
        acc_pad[:, ch] = sosfilt(acc_shelf, acc_pad[:, ch]).astype(np.float32)

    mel_wet = _apply_hall_reverb(
        mel_pad, sr, wet=0.12, rt60=1.55, lpf_hz=4400.0, seed=20261, early_scale=0.80
    )
    acc_wet = _apply_hall_reverb(
        acc_pad, sr, wet=0.28, rt60=2.35, lpf_hz=3000.0, seed=20262, early_scale=1.25
    )

    mel_rms_pre = _active_vocal_rms(mel_wet, sr, lead_only_notes)
    acc_rms_pre = _active_vocal_rms(acc_wet, sr, lead_only_notes)
    if mel_rms_pre > 1e-6 and acc_rms_pre > 1e-6:
        raw_gap_db = 20.0 * math.log10(mel_rms_pre / acc_rms_pre)
        adj_db = float(np.clip(target_lead_db - raw_gap_db, -14.0, 18.0))
        mel_gain = 10.0 ** ((0.5 * adj_db) / 20.0)
        acc_gain = 10.0 ** ((-0.5 * adj_db) / 20.0)
    else:
        raw_gap_db = 0.0
        mel_gain = acc_gain = 1.0

    mel_bal = mel_wet * mel_gain
    acc_bal = acc_wet * acc_gain
    mel_rms_post = _active_vocal_rms(mel_bal, sr, lead_only_notes)
    acc_rms_post = _active_vocal_rms(acc_bal, sr, lead_only_notes)
    final_gap_db = (
        20.0 * math.log10(mel_rms_post / max(1e-9, acc_rms_post)) if mel_rms_post > 1e-9 else 0.0
    )

    blended = mel_bal + acc_bal
    fade_n = min(len(blended), int(1.2 * sr))
    if fade_n > 1:
        blended[-fade_n:] *= (
            0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        )[:, None]

    rms_raw = float(np.sqrt(np.mean(blended**2)))
    if rms_raw > 1e-6:
        target_rms = 10.0 ** (-17.2 / 20.0)
        blended = blended * min(4.0, target_rms / rms_raw)

    knee = 0.62
    mag = np.abs(blended)
    over = mag > knee
    if np.any(over):
        blended[over] = np.sign(blended[over]) * (
            knee + (1.0 - knee) * np.tanh((mag[over] - knee) / (1.0 - knee))
        )

    ceiling_lin = 10.0 ** (MASTER_WAV_CEILING_DB / 20.0)
    tp_db = _measure_true_peak_db(blended)
    if tp_db > MASTER_WAV_CEILING_DB:
        blended *= ceiling_lin / (10.0 ** (tp_db / 20.0))

    blended = np.clip(blended, -ceiling_lin, ceiling_lin).astype(np.float32)
    sf.write(str(wav_out), blended, sr, subtype="PCM_16")
    rms_out = float(np.sqrt(np.mean(blended**2)))
    tp_final = _measure_true_peak_db(blended)

    mix_stats = {
        "raw_stem_gap_db": round(raw_gap_db, 2),
        "final_vocal_lead_db": round(final_gap_db, 2),
        "mel_gain_db": round(20.0 * math.log10(mel_gain), 2),
        "acc_gain_db": round(20.0 * math.log10(acc_gain), 2),
    }
    return float(len(blended) / sr), rms_out, tp_final, backend_label, mix_stats


def _measure_encoded_audio_stats(path: Path) -> tuple[float, float, float]:
    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        return (-120.0, -120.0, -120.0)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(path),
                "-vn",
                "-acodec",
                "pcm_f32le",
                "-ar",
                str(SAMPLE_RATE),
                tmp.name,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        data, _ = sf.read(tmp.name, dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(data**2)))
    pk = float(np.max(np.abs(data)))
    return (
        20.0 * math.log10(max(1e-9, rms)),
        20.0 * math.log10(max(1e-9, pk)),
        _measure_true_peak_db(data),
    )


def _load_font(
    candidates: list[tuple[str, int]], size: int
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str, index in candidates:
        if Path(path_str).exists():
            return ImageFont.truetype(str(path_str), size, index=index)
    return ImageFont.load_default()


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    tracking: float = 0.0,
    anchor: str = "la",
) -> None:
    if tracking <= 0.0 or len(text) <= 1:
        draw.text(pos, text, font=font, fill=fill, anchor=anchor)
        return
    widths = [draw.textlength(ch, font=font) for ch in text]
    total_w = sum(widths) + tracking * (len(text) - 1)
    x, y = pos
    if anchor.startswith("r"):
        x -= total_w
    elif anchor.startswith("m"):
        x -= total_w / 2.0
    cur_x = x
    v_anchor = "l" + anchor[1:] if len(anchor) > 1 else "la"
    for ch, w in zip(text, widths, strict=True):
        draw.text((cur_x, y), ch, font=font, fill=fill, anchor=v_anchor)
        cur_x += w + tracking


def _build_keyboard_layout(
    low_midi: int, high_midi: int, x_offset: int, width: int
) -> dict[int, tuple[int, int, bool]]:
    white_keys = [p for p in range(low_midi, high_midi + 1) if (p % 12) not in _BLACK_PCS]
    white_w = width / float(len(white_keys))
    layout: dict[int, tuple[int, int, bool]] = {}
    w_idx = 0
    for p in range(low_midi, high_midi + 1):
        if (p % 12) not in _BLACK_PCS:
            layout[p] = (
                x_offset + int(round(w_idx * white_w)),
                x_offset + int(round((w_idx + 1) * white_w)),
                False,
            )
            w_idx += 1
    for p in range(low_midi, high_midi + 1):
        if (p % 12) in _BLACK_PCS:
            left = layout.get(p - 1, (x_offset, x_offset + int(white_w), False))
            right = layout.get(p + 1, (left[1], left[1] + int(white_w), False))
            center = left[1] if p - 1 in layout else right[0]
            bw = max(5, int(round(white_w * 0.60)))
            layout[p] = (center - bw // 2, center + bw // 2, True)
    return layout


def _compute_waveform_bars(wav_path: Path, n_bars: int = 96) -> np.ndarray:
    audio, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1)
    if len(mono) < n_bars:
        return np.full(n_bars, 0.25, dtype=np.float32)
    chunk = len(mono) // n_bars
    bars = np.array(
        [float(np.sqrt(np.mean(mono[i * chunk : (i + 1) * chunk] ** 2))) for i in range(n_bars)],
        dtype=np.float32,
    )
    peak = float(np.max(bars))
    if peak > 1e-6:
        bars = (bars / peak) ** 0.72
    return np.clip(bars, 0.08, 1.0)


def _make_radial_background(pal: Palette) -> Image.Image:
    yy, xx = np.mgrid[0:VIDEO_HEIGHT, 0:VIDEO_WIDTH].astype(np.float32)
    nx = (xx - VIDEO_WIDTH * 0.5) / (VIDEO_WIDTH * 0.62)
    ny = (yy - VIDEO_HEIGHT * 0.42) / (VIDEO_HEIGHT * 0.72)
    dist = np.clip(nx * nx + ny * ny, 0.0, 1.35) / 1.35
    bg = np.array(pal.bg, dtype=np.float32)
    edge = np.array(pal.bg_edge, dtype=np.float32)
    arr = bg[None, None, :] * (1.0 - dist[:, :, None]) + edge[None, None, :] * dist[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _format_key_label(ks: str) -> str:
    ks = (ks or "C").strip()
    if ks.endswith("m") and not ks.lower().endswith("maj"):
        return f"{ks[:-1].upper()} MINOR"
    return f"{ks.upper()} MAJOR"


def _prepare_static_canvas(
    arr: PianoArrangement,
    title: str,
    subtitle: str,
    pal: Palette,
    key_layout: dict[int, tuple[int, int, bool]],
    duration_sec: float,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> Image.Image:
    canvas = _make_radial_background(pal)
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (MARGIN_X, 28),
        _truncate_display(title, 34),
        font=fonts["serif_title"],
        fill=pal.ink,
        anchor="la",
    )
    _draw_tracked_text(
        draw,
        (MARGIN_X + 1, 74),
        _truncate_display(subtitle, 56).upper(),
        font=fonts["sans_sub"],
        fill=pal.muted,
        tracking=1.6,
        anchor="la",
    )
    meta_top = f"{_format_key_label(arr.key_signature)}  ·  {arr.time_signature}  ·  {int(round(arr.tempo_bpm))} BPM"
    meta_bot = "VOCAL-FORWARD GRAND PIANO"
    _draw_tracked_text(
        draw,
        (VIDEO_WIDTH - MARGIN_X, 42),
        meta_top,
        font=fonts["mono_meta"],
        fill=pal.ink,
        tracking=1.0,
        anchor="ra",
    )
    _draw_tracked_text(
        draw,
        (VIDEO_WIDTH - MARGIN_X, 68),
        meta_bot,
        font=fonts["mono_small"],
        fill=pal.muted,
        tracking=1.3,
        anchor="ra",
    )

    draw.line([(MARGIN_X, HEADER_BOTTOM), (VIDEO_WIDTH - MARGIN_X, HEADER_BOTTOM)], pal.hairline, 1)
    for midi_pitch, (x0, _x1, is_black) in key_layout.items():
        if not is_black and midi_pitch % 12 == 0:
            draw.line([(x0, STAGE_TOP), (x0, ROLL_BOTTOM - 2)], fill=pal.beat_line, width=1)
            oct_num = (midi_pitch // 12) - 1
            if 1 <= oct_num <= 7:
                draw.text(
                    (x0 + 4, STAGE_TOP + 10),
                    f"C{oct_num}",
                    font=fonts["mono_tiny"],
                    fill=pal.muted,
                    anchor="la",
                )

    ly = STAGE_TOP + 12
    rx_end = VIDEO_WIDTH - MARGIN_X - 4
    draw.text((rx_end, ly), "ACCOMP", font=fonts["mono_tiny"], fill=pal.muted, anchor="rm")
    dot_a = rx_end - draw.textlength("ACCOMP", font=fonts["mono_tiny"]) - 10
    draw.ellipse([dot_a - 3, ly - 3, dot_a + 3, ly + 3], fill=pal.acc_fill)
    vox_x = dot_a - 18
    draw.text((vox_x, ly), "VOCAL", font=fonts["mono_tiny"], fill=pal.vox_fill, anchor="rm")
    dot_v = vox_x - draw.textlength("VOCAL", font=fonts["mono_tiny"]) - 10
    draw.ellipse([dot_v - 3, ly - 3, dot_v + 3, ly + 3], fill=pal.vox_fill)

    draw.line([(MARGIN_X, ROLL_BOTTOM), (VIDEO_WIDTH - MARGIN_X, ROLL_BOTTOM)], pal.hairline, 1)
    secs = max(0, int(duration_sec))
    draw.text(
        (VIDEO_WIDTH - MARGIN_X, 692),
        f"{secs // 60:02d}:{secs % 60:02d}",
        font=fonts["mono_small"],
        fill=pal.muted,
        anchor="rm",
    )
    return canvas


def _render_frame(
    t_now: float,
    duration_sec: float,
    arr: PianoArrangement,
    pal: Palette,
    ordered_notes: list[tuple[NoteEvent, int]],
    static_canvas: Image.Image,
    bg_fade_strip: np.ndarray,
    top_fade_alpha: np.ndarray,
    key_layout: dict[int, tuple[int, int, bool]],
    waveform_bars: np.ndarray,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> Image.Image:
    lookahead = LOOKAHEAD_SEC
    roll_h = ROLL_BOTTOM - STAGE_TOP
    t_top = t_now + lookahead
    img = static_canvas.copy()
    draw = ImageDraw.Draw(img)

    try:
        beats_per_bar = int(arr.time_signature.split("/")[0])
    except Exception:
        beats_per_bar = 4
    beat_sec = 60.0 / max(20.0, arr.tempo_bpm)
    for b_idx in range(
        max(0, int(math.floor(t_now / beat_sec))), int(math.ceil(t_top / beat_sec)) + 1
    ):
        b_time = b_idx * beat_sec
        if t_now <= b_time <= t_top:
            y = ROLL_BOTTOM - int(round(((b_time - t_now) / lookahead) * roll_h))
            if STAGE_TOP <= y < ROLL_BOTTOM:
                col = pal.bar_line if (b_idx % beats_per_bar) == 0 else pal.beat_line
                draw.line([(MARGIN_X, y), (VIDEO_WIDTH - MARGIN_X, y)], fill=col, width=1)

    visible: list[tuple[int, NoteEvent]] = []
    for note, layer in ordered_notes:
        if note.start > t_top:
            break
        if note.end < t_now - 0.02 or note.pitch not in key_layout:
            continue
        visible.append((layer, note))
    visible.sort(key=lambda pair: (pair[0], pair[1].start, pair[1].pitch))

    halo_rects: list[tuple[int, int, int, int]] = []
    active_pitches: dict[int, int] = {}
    for layer, note in visible:
        x0, x1, is_black = key_layout[note.pitch]
        y_bot = ROLL_BOTTOM - int(round(((note.start - t_now) / lookahead) * roll_h))
        y_top = ROLL_BOTTOM - int(round(((note.end - t_now) / lookahead) * roll_h))
        y0 = max(STAGE_TOP, min(ROLL_BOTTOM - 2, y_top))
        y1 = max(STAGE_TOP, min(ROLL_BOTTOM - 2, y_bot))
        if y1 <= y0:
            y1 = min(ROLL_BOTTOM - 2, y0 + 3)

        key_w = x1 - x0
        inset = (1 if key_w >= 10 else 0) if layer == 2 else (2 if key_w >= 14 else 1)
        rx0 = x0 + inset
        rx1 = max(rx0 + 2, x1 - inset)
        is_active = note.start <= t_now <= note.end

        if layer == 2:
            fill = pal.vox_dark if is_black else pal.vox_fill
            edge = pal.vox_edge
            outline = edge if is_active else (250, 238, 210)
            outline_w = 1
            if is_active:
                halo_rects.append(
                    (rx0 - 3, max(STAGE_TOP, y0 - 2), rx1 + 3, min(ROLL_BOTTOM - 1, y1 + 2))
                )
        elif layer == 1:
            fill = pal.dbl_dark if is_black else pal.dbl_fill
            edge = pal.dbl_edge
            outline = edge if is_active else None
            outline_w = 1 if is_active else 0
        else:
            fill = pal.acc_dark if is_black else pal.acc_fill
            edge = pal.acc_edge
            outline = edge if is_active else None
            outline_w = 1 if is_active else 0

        draw.rounded_rectangle(
            [rx0, y0, rx1, y1],
            radius=min(4, max(1, (rx1 - rx0) // 3)),
            fill=fill,
            outline=outline,
            width=outline_w,
        )
        if is_active:
            if layer >= active_pitches.get(note.pitch, -1):
                active_pitches[note.pitch] = layer
            draw.rectangle([rx0, ROLL_BOTTOM - 4, rx1, ROLL_BOTTOM - 1], fill=edge)

    frame_np = np.asarray(img, dtype=np.float32)
    if halo_rects:
        halo_col = np.array(pal.vox_halo, dtype=np.float32)
        for hx0, hy0, hx1, hy1 in halo_rects:
            xa, xb = max(MARGIN_X, hx0), min(VIDEO_WIDTH - MARGIN_X, hx1)
            if xb > xa and hy1 > hy0:
                frame_np[hy0:hy1, xa:xb] = np.clip(
                    frame_np[hy0:hy1, xa:xb] * 0.88 + halo_col * 0.14, 0, 255
                )

    fade_h = top_fade_alpha.shape[0]
    roi = frame_np[STAGE_TOP : STAGE_TOP + fade_h, MARGIN_X : VIDEO_WIDTH - MARGIN_X]
    frame_np[STAGE_TOP : STAGE_TOP + fade_h, MARGIN_X : VIDEO_WIDTH - MARGIN_X] = (
        bg_fade_strip * (1.0 - top_fade_alpha) + roi * top_fade_alpha
    )
    img = Image.fromarray(np.clip(frame_np, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    pedal_down = any(p.start <= t_now <= p.end for p in arr.pedal_events)
    draw.rectangle(
        [MARGIN_X, ROLL_BOTTOM - 2, VIDEO_WIDTH - MARGIN_X, ROLL_BOTTOM],
        fill=pal.pedal_active if pedal_down else pal.pedal_idle,
    )

    for p, (x0, x1, is_black) in key_layout.items():
        if is_black:
            continue
        if p in active_pitches:
            lyr = active_pitches[p]
            fill = pal.active_vox_white if lyr >= 1 else pal.active_acc_white
            cap = pal.vox_edge if lyr == 2 else (pal.dbl_edge if lyr == 1 else pal.acc_edge)
        else:
            fill, cap = pal.white_key, None
        draw.rectangle(
            [x0, ROLL_BOTTOM + 1, x1, KB_BOTTOM], fill=fill, outline=pal.white_border, width=1
        )
        if cap is not None:
            draw.rectangle([x0 + 2, ROLL_BOTTOM + 2, x1 - 2, ROLL_BOTTOM + 5], fill=cap)

    bk_bottom = ROLL_BOTTOM + int(round(KB_HEIGHT * 0.62))
    for p, (x0, x1, is_black) in key_layout.items():
        if not is_black:
            continue
        if p in active_pitches:
            lyr = active_pitches[p]
            fill = pal.active_vox_black if lyr >= 1 else pal.active_acc_black
            cap = pal.vox_edge if lyr == 2 else (pal.dbl_edge if lyr == 1 else pal.acc_edge)
        else:
            fill, cap = pal.black_key, None
        draw.rectangle([x0, ROLL_BOTTOM + 1, x1, bk_bottom], fill=fill)
        if cap is not None:
            draw.rectangle([x0 + 1, bk_bottom - 4, x1 - 1, bk_bottom - 1], fill=cap)

    s_now = max(0, int(t_now))
    draw.text(
        (MARGIN_X, 692),
        f"{s_now // 60:02d}:{s_now % 60:02d}",
        font=fonts["mono_small"],
        fill=pal.ink,
        anchor="lm",
    )
    progress = max(0.0, min(1.0, t_now / max(0.1, duration_sec)))
    bar_x0, bar_x1 = MARGIN_X + 62, VIDEO_WIDTH - MARGIN_X - 62
    n_bars = len(waveform_bars)
    step = (bar_x1 - bar_x0) / float(n_bars)
    for i, amp in enumerate(waveform_bars):
        bx = int(round(bar_x0 + i * step + step * 0.5))
        half_h = max(1, int(round(amp * 11.0)))
        col = pal.wave_active if (i / float(max(1, n_bars - 1))) <= progress else pal.wave_idle
        draw.line([(bx, 692 - half_h), (bx, 692 + half_h)], fill=col, width=2)
    return img


def _render_video_and_poster(
    arr: PianoArrangement,
    title: str,
    subtitle: str,
    melody_key_set: set[tuple[int, int]],
    double_key_set: set[tuple[int, int]],
    wav_path: Path,
    mp4_path: Path,
    poster_path: Path,
    duration_sec: float,
) -> None:
    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg (or imageio-ffmpeg) is required for video rendering.")

    pal = PALETTE_DUSK
    key_layout = _build_keyboard_layout(21, 108, MARGIN_X, CONTENT_W)

    def note_layer(n: NoteEvent) -> int:
        k = _note_key(n)
        if k in melody_key_set:
            return 2
        if k in double_key_set:
            return 1
        return 0

    ordered_notes = sorted(
        [(n, note_layer(n)) for n in (*arr.lh_notes, *arr.rh_notes)],
        key=lambda pair: (pair[0].start, pair[1], pair[0].pitch),
    )

    fonts = {
        "serif_title": _load_font(
            [
                ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 2),
                ("/usr/share/fonts/opentype/urw-base35/P052-Roman.otf", 0),
                ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 0),
            ],
            32,
        ),
        "sans_sub": _load_font(
            [
                ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
                ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
            ],
            12,
        ),
        "mono_meta": _load_font(
            [
                ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ],
            12,
        ),
        "mono_small": _load_font(
            [
                ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ],
            11,
        ),
        "mono_tiny": _load_font(
            [
                ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ],
            10,
        ),
    }

    static_canvas = _prepare_static_canvas(
        arr, title, subtitle, pal, key_layout, duration_sec, fonts
    )
    t_fade = np.linspace(0.0, 1.0, 86, dtype=np.float32)
    top_fade_alpha = (t_fade * t_fade)[:, None, None]
    bg_fade_strip = np.asarray(static_canvas, dtype=np.float32)[
        STAGE_TOP : STAGE_TOP + 86, MARGIN_X : VIDEO_WIDTH - MARGIN_X
    ].copy()
    waveform_bars = _compute_waveform_bars(wav_path, n_bars=96)

    poster_t = max(0.5, min(max(0.5, duration_sec - 0.8), duration_sec * POSTER_FRACTION))
    poster_img = _render_frame(
        poster_t,
        duration_sec,
        arr,
        pal,
        ordered_notes,
        static_canvas,
        bg_fade_strip,
        top_fade_alpha,
        key_layout,
        waveform_bars,
        fonts,
    )
    poster_img.save(str(poster_path), format="PNG", optimize=True)

    total_frames = max(1, int(math.ceil(duration_sec * VIDEO_FPS)))
    for crf in (22, 25, 28):
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
            "-r",
            str(VIDEO_FPS),
            "-i",
            "-",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-tune",
            "animation",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(SAMPLE_RATE),
            "-movflags",
            "+faststart",
            "-shortest",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for frame_idx in range(total_frames):
                t_now = frame_idx / float(VIDEO_FPS)
                frame = _render_frame(
                    t_now,
                    duration_sec,
                    arr,
                    pal,
                    ordered_notes,
                    static_canvas,
                    bg_fade_strip,
                    top_fade_alpha,
                    key_layout,
                    waveform_bars,
                    fonts,
                )
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
            stderr = proc.stderr.read().decode(errors="ignore") if proc.stderr else ""
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg video render failed ({rc}): {stderr.strip()[-600:]}")
        if mp4_path.stat().st_size <= MAX_MP4_BYTES or crf == 28:
            break


def _render_bundle(
    *,
    track_id: str,
    title: str,
    subtitle: str,
    style: ArrangementStyle,
    difficulty: Difficulty,
    description: str,
    arr: PianoArrangement,
    melody_stem_notes: list[NoteEvent],
    accomp_stem_notes: list[NoteEvent],
    lead_only_notes: list[NoteEvent],
    melody_key_set: set[tuple[int, int]],
    double_key_set: set[tuple[int, int]],
    target_lead_db: float,
    media_dir: Path,
    video_preset: str = DEFAULT_VIDEO_PRESET,
    video_backend: str = "auto",
    on_stage: Callable[[str], None] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    media_dir.mkdir(parents=True, exist_ok=True)
    for old_svg in media_dir.glob(f"{track_id}_page_*.svg"):
        old_svg.unlink()

    midi_path = media_dir / f"{track_id}.mid"
    mp3_path = media_dir / f"{track_id}.mp3"
    mp4_path = media_dir / f"{track_id}.mp4"
    poster_path = media_dir / "poster.png"

    if on_stage:
        on_stage("Engraving Grand Staff sheet music…")
    write_midi(arr, midi_path)
    musicxml_path, svg_paths, pdf_path = render_sheet_music(
        arr,
        output_dir=media_dir,
        stem=track_id,
        render_svg=True,
        render_pdf=True,
    )
    if pdf_path is None or not svg_paths:
        raise RuntimeError(f"Sheet music export incomplete for {track_id}")

    with tempfile.TemporaryDirectory(prefix=f"pc_render_{track_id[:16]}_") as td:
        tmp = Path(td)
        master_wav = tmp / f"{track_id}_master.wav"
        if on_stage:
            on_stage("Rendering stereo grand piano audio…")
        sfz_path = find_default_sfz()
        rendered_unified_sfz = False
        if sfz_path is not None:
            try:
                render_midi_to_wav(
                    midi_path,
                    master_wav,
                    soundfont_path=sfz_path,
                    sample_rate=SAMPLE_RATE,
                    backend="pysfizz",
                )
                wav_check, sr_check = sf.read(str(master_wav), dtype="float32", always_2d=True)
                dur_sec = len(wav_check) / float(max(1, sr_check))
                rms_wav = float(np.sqrt(np.mean(wav_check**2)))
                tp_wav_db = _measure_true_peak_db(wav_check)
                backend_label = f"pysfizz ({sfz_path.name})"
                mix_stats = {"mode": "unified_sfz"}
                rendered_unified_sfz = True
            except Exception as exc:
                print(f"[WARN] pysfizz failed ({exc}); falling back to stem master render.")

        if not rendered_unified_sfz:
            dur_sec, rms_wav, tp_wav_db, backend_label, mix_stats = _render_stems_and_master(
                melody_notes=melody_stem_notes,
                accomp_notes=accomp_stem_notes,
                lead_only_notes=lead_only_notes,
                pedal_events=arr.pedal_events,
                tempo_bpm=arr.tempo_bpm,
                time_signature=arr.time_signature,
                target_lead_db=target_lead_db,
                tmp_dir=tmp,
                wav_out=master_wav,
            )
        if rms_wav < 0.002:
            raise RuntimeError(f"Master audio appears silent: rms={rms_wav}")

        encode_audio(master_wav, mp3_path, bitrate=MP3_BITRATE)
        mp3_rms_db, mp3_pk_db, mp3_tp_db = _measure_encoded_audio_stats(mp3_path)
        if mp3_tp_db > MAX_DECODED_TP_DB:
            trim_db = (MAX_DECODED_TP_DB - 0.15) - mp3_tp_db
            wav_subtype = sf.info(str(master_wav)).subtype or "PCM_16"
            wav_data, sr = sf.read(str(master_wav), dtype="float32", always_2d=True)
            wav_data *= 10.0 ** (trim_db / 20.0)
            sf.write(str(master_wav), wav_data, sr, subtype=wav_subtype)
            tp_wav_db += trim_db
            encode_audio(master_wav, mp3_path, bitrate=MP3_BITRATE)
            mp3_rms_db, mp3_pk_db, mp3_tp_db = _measure_encoded_audio_stats(mp3_path)

        if on_stage:
            on_stage("Rendering glowing piano video…")
        video_info: dict[str, object] = {"backend": "cpu-pillow"}
        rendered_gpu_video = False
        if video_backend != "cpu":
            try:
                from piano_cover.render.gpu_video import render_gpu_piano_video

                video_info = render_gpu_piano_video(
                    arrangement=arr,
                    wav_path=master_wav,
                    mp4_path=mp4_path,
                    poster_path=poster_path,
                    title=title,
                    subtitle=subtitle,
                    preset_name=video_preset,
                )
                rendered_gpu_video = True
            except Exception as exc:
                if video_backend == "gpu":
                    raise
                print(f"[WARN] GPU video failed ({exc}); falling back to CPU Pillow renderer.")

        if not rendered_gpu_video:
            _render_video_and_poster(
                arr=arr,
                title=title,
                subtitle=subtitle,
                melody_key_set=melody_key_set,
                double_key_set=double_key_set,
                wav_path=master_wav,
                mp4_path=mp4_path,
                poster_path=poster_path,
                duration_sec=dur_sec,
            )
        mp4_rms_db, mp4_pk_db, mp4_tp_db = _measure_encoded_audio_stats(mp4_path)

    manifest: dict[str, object] = {
        "id": track_id,
        "title": title,
        "subtitle": subtitle,
        "style": style.value,
        "difficulty": difficulty.value,
        "tempo_bpm": round(float(arr.tempo_bpm), 1),
        "key_signature": arr.key_signature,
        "time_signature": arr.time_signature,
        "duration_sec": round(dur_sec, 1),
        "audio_url": f"/media/{track_id}/{mp3_path.name}",
        "video_url": f"/media/{track_id}/{mp4_path.name}",
        "poster_url": f"/media/{track_id}/{poster_path.name}",
        "midi_url": f"/media/{track_id}/{midi_path.name}",
        "musicxml_url": f"/media/{track_id}/{musicxml_path.name}",
        "pdf_url": f"/media/{track_id}/{pdf_path.name}",
        "svg_urls": [f"/media/{track_id}/{p.name}" for p in svg_paths],
        "rh_notes": len(arr.rh_notes),
        "lh_notes": len(arr.lh_notes),
        "description": description,
    }
    cf_api.validate_track_manifest(manifest)

    render_stats: dict[str, object] = {
        "audio_backend": backend_label,
        "video_backend": video_info.get("backend", "cpu-pillow"),
        "stem_mix": mix_stats,
        "wav_tp_db": round(tp_wav_db, 2),
        "mp3_rms_db": round(mp3_rms_db, 2),
        "mp3_peak_db": round(mp3_pk_db, 2),
        "mp3_tp_db": round(mp3_tp_db, 2),
        "mp4_rms_db": round(mp4_rms_db, 2),
        "mp4_peak_db": round(mp4_pk_db, 2),
        "mp4_tp_db": round(mp4_tp_db, 2),
        "mp3_bytes": mp3_path.stat().st_size,
        "mp4_bytes": mp4_path.stat().st_size,
        "pdf_bytes": pdf_path.stat().st_size,
        "svg_count": len(svg_paths),
    }
    return manifest, render_stats


def _load_request_spec(args: argparse.Namespace) -> RequestSpec:
    if args.request_json:
        raw = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
        return RequestSpec(
            request_id=str(raw.get("id") or args.request_id or "") or None,
            query=str(raw.get("query") or args.query or "").strip(),
            artist=str(raw.get("artist") or args.artist or "").strip(),
            source_url=str(raw.get("source_url") or args.source_url or "").strip(),
            notes=str(raw.get("notes") or args.notes or "").strip(),
            song_title=str(raw.get("song_title") or "").strip(),
            sheet_only=bool(raw.get("sheet_only")) or bool(args.sheet_only),
        )
    if args.request_id:
        cached = Path(f"/tmp/pc_req_{args.request_id}.json")
        if cached.is_file():
            raw = json.loads(cached.read_text(encoding="utf-8"))
            return RequestSpec(
                request_id=args.request_id,
                query=str(raw.get("query") or args.query or "").strip(),
                artist=str(raw.get("artist") or args.artist or "").strip(),
                source_url=str(raw.get("source_url") or args.source_url or "").strip(),
                notes=str(raw.get("notes") or args.notes or "").strip(),
                song_title=str(raw.get("song_title") or "").strip(),
                sheet_only=bool(raw.get("sheet_only")) or bool(args.sheet_only),
            )
        row = cf_api.get_request(args.request_id)
        if not row:
            raise RuntimeError(f"Request {args.request_id!r} not found via GET /api/requests.")
        return RequestSpec(
            request_id=args.request_id,
            query=str(row.get("query") or "").strip(),
            artist=str(row.get("artist") or "").strip(),
            source_url=str(row.get("source_url") or "").strip(),
            notes=str(row.get("notes") or "").strip(),
            song_title=str(row.get("song_title") or "").strip(),
            sheet_only=bool(row.get("sheet_only")) or bool(args.sheet_only),
        )
    if not args.query:
        raise ValueError("Provide either --request-id, --request-json, or --query.")
    return RequestSpec(
        request_id=None,
        query=args.query.strip(),
        artist=(args.artist or "").strip(),
        source_url=(args.source_url or "").strip(),
        notes=(args.notes or "").strip(),
        sheet_only=bool(args.sheet_only),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fulfill a piano-cover song request end-to-end.")
    parser.add_argument("--request-id", default="", help="D1 request id to fulfill.")
    parser.add_argument("--request-json", default="", help="Optional cached request JSON path.")
    parser.add_argument("--query", default="", help="Song query for local/dry-run mode.")
    parser.add_argument("--artist", default="", help="Optional artist name.")
    parser.add_argument("--source-url", default="", help="Optional reference HTTP/HTTPS URL.")
    parser.add_argument("--notes", default="", help="Optional arrangement notes.")
    parser.add_argument("--track-id", default="", help="Optional explicit track slug override.")
    parser.add_argument(
        "--sheet", default="", help="Local path or URL to symbolic or PDF/image sheet music."
    )
    parser.add_argument(
        "--sheet-only",
        action="store_true",
        help="Fail cleanly if no legally accessible public sheet music is found.",
    )
    parser.add_argument("--from-audio", action="store_true", help="Skip Phase 1 sheet search.")
    parser.add_argument("--dry-run", action="store_true", help="Skip D1 updates and R2 uploads.")
    parser.add_argument("--output-dir", default="", help="Output directory for rendered bundle.")
    parser.add_argument(
        "--composers",
        default=",".join(DEFAULT_COMPOSERS),
        help="Comma-separated Pop2Piano composers to benchmark.",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=105.0,
        help="Target maximum duration in seconds (default: 105).",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument(
        "--vocal-engine",
        default="auto",
        choices=("auto", "roformer", "demucs"),
        help="Vocal separation/composition backend for full-band audio fallback.",
    )
    parser.add_argument(
        "--blueprint",
        default="",
        help="Optional ArrangementBlueprint JSON path for the locked-vocal composer.",
    )
    parser.add_argument(
        "--cleanup-patch",
        default="",
        help="Optional VocalCleanupPatch JSON path for the locked-vocal composer.",
    )
    parser.add_argument(
        "--video-preset",
        default=DEFAULT_VIDEO_PRESET,
        choices=("obsidian-gold", "aurora-embers", "nocturne-amber"),
        help="Visual preset for the ModernGL HDR piano video renderer.",
    )
    parser.add_argument(
        "--video-backend",
        default="auto",
        choices=("auto", "gpu", "cpu"),
        help="Piano video rendering backend (default: auto -> GPU EGL with CPU fallback).",
    )
    parser.add_argument(
        "--neural-express",
        action="store_true",
        help="Optionally blend SyMuPe/PianoFlow-base neural expression (CC-BY-NC-SA 4.0 weights).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    req = _load_request_spec(args)
    if not req.query:
        raise ValueError("Request query is empty.")

    title_hint, artist_hint = _split_query_title_artist(req.query, req.artist)
    track_id = (
        args.track_id.strip()
        if args.track_id
        else _slugify_track_id(
            f"{title_hint} {artist_hint}".strip(), seed=req.request_id or req.query
        )
    )
    media_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (REPO_ROOT / "outputs" / "requests" / track_id)
    )
    media_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    composers = (
        tuple(c.strip() for c in args.composers.split(",") if c.strip()) or DEFAULT_COMPOSERS
    )

    try:
        sheet_hit: tuple[Path, str] | None = None
        source_match: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix="pc_work_") as work_tmp:
            work_dir = Path(work_tmp)
            if not args.from_audio:
                _safe_update_request(
                    req.request_id,
                    args.dry_run,
                    status="searching_sheet",
                    stage_message="Searching open symbolic sheet music catalogs…",
                )
                if args.sheet:
                    sheet_hit = _resolve_sheet_input(args.sheet, req, work_dir)
                else:
                    sheet_hit = _resolve_sheet_input(None, req, work_dir)

            if sheet_hit is not None:
                score_path, source_label = sheet_hit
                source_match = {
                    "url": source_label,
                    "title": score_path.name,
                    "channel": "public_score",
                    "score": None,
                }
                is_omr = score_path.suffix.lower() in OMR_SHEET_EXTS
                if is_omr:
                    from piano_cover.omr.recognizer import run_omr

                    source_kind = "sheet_music_omr"
                    _safe_update_request(
                        req.request_id,
                        args.dry_run,
                        status="converting",
                        source_kind=source_kind,
                        stage_message="Recognizing PDF/image sheet music via OMR (homr)…",
                    )
                    score_path = run_omr(score_path, work_dir / "omr", backend="auto", max_pages=8)
                else:
                    source_kind = "sheet_music"
                _safe_update_request(
                    req.request_id,
                    args.dry_run,
                    status="converting",
                    source_kind=source_kind,
                    stage_message="Arranging sheet music with vocal-forward voicing…",
                )
                (
                    arr,
                    mel_stem,
                    acc_stem,
                    lead_only,
                    mel_keys,
                    dbl_keys,
                    arr_stats,
                ) = _prepare_sheet_arrangement(
                    score_path=score_path,
                    req=req,
                    source_label=source_label,
                    max_duration_sec=args.max_duration,
                )
                title = arr.metadata.title
                subtitle = (
                    f"{arr.metadata.artist} · Sheet-Music Arrangement (OMR)"
                    if is_omr
                    else f"{arr.metadata.artist} · Sheet-Music Piano Arrangement"
                )
                origin_label = (
                    "PDF/image sheet music recognized via homr OMR"
                    if is_omr
                    else "symbolic sheet music"
                )
                description = (
                    f"Vocal-forward grand piano arrangement built from {origin_label} "
                    f"({arr_stats['score_kind']} score, cantabile soprano melody vel 88–114 above "
                    f"warm accompaniment vel 40–76, max_span=12, CC64 sustain pedaling), "
                    f"rendered on studio concert grand piano with highlighted melody ribbons."
                )
                target_lead_db = TARGET_VOCAL_LEAD_DB_SHEET
                style = ArrangementStyle.BALLAD
                difficulty = Difficulty.INTERMEDIATE
            elif args.sheet_only or req.sheet_only:
                raise RuntimeError(
                    "No legally accessible public sheet music found (sheet-music-only mode enabled). "
                    "Paste a direct public sheet URL (.musicxml/.mxl/.mid/.pdf) or uncheck "
                    "'Sheet music only' to allow solo-piano transcription."
                )
            else:
                transkun_done = False
                skip_solo_search = bool(
                    req.source_url and _is_http_url(req.source_url)
                ) or _detect_full_band_request(req.notes)

                if not skip_solo_search:
                    _safe_update_request(
                        req.request_id,
                        args.dry_run,
                        status="converting",
                        source_kind="solo_piano_transcription",
                        stage_message="Searching for solo piano cover…",
                    )
                    solo_match: dict[str, Any] = {}
                    solo_hit = _fetch_solo_piano_cover_ytdlp(req, work_dir, match_out=solo_match)
                    if solo_hit is not None:
                        solo_wav, solo_title_hint, solo_artist, solo_url = solo_hit
                        source_match = solo_match or {
                            "url": solo_url,
                            "title": solo_title_hint,
                            "channel": solo_artist,
                            "score": None,
                        }
                        matched_display = _truncate_display(
                            str(source_match.get("title") or solo_title_hint), 60
                        )
                        try:
                            source_kind = "solo_piano_transcription"
                            _safe_update_request(
                                req.request_id,
                                args.dry_run,
                                status="converting",
                                source_kind=source_kind,
                                stage_message=(
                                    f"Transcribing solo piano cover: {matched_display}…"
                                ),
                            )
                            (
                                arr,
                                mel_stem,
                                acc_stem,
                                lead_only,
                                mel_keys,
                                dbl_keys,
                                arr_stats,
                            ) = _build_transkun_arrangement(
                                full_wav=solo_wav,
                                title=req.song_title.strip() or solo_title_hint,
                                artist=solo_artist,
                                source_url=solo_url,
                                max_duration_sec=args.max_duration,
                                work_dir=work_dir,
                                device=device,
                            )
                            title = req.song_title.strip() or solo_title_hint
                            artist = artist_hint or solo_artist
                            subtitle = f"{artist} · Solo Piano Transcription (transkun v2)"
                            description = (
                                f"Solo piano transcription via transkun v2 hand-split with piano-cover "
                                f"({arr_stats['final_notes']} notes, {arr_stats['pedal_events']} CC64 "
                                f"pedal events, max_span=12), sourced from {matched_display} "
                                f"and re-synthesized on studio concert grand piano "
                                f"(Accurate-Salamander SFZ / grand piano)."
                            )
                            style = ArrangementStyle.VIRTUOSO
                            difficulty = Difficulty.ADVANCED
                            target_lead_db = 2.5
                            transkun_done = True
                        except Exception as exc:
                            print(
                                f"[WARN] Solo piano transkun pass failed ({exc}); "
                                "falling back to full audio."
                            )

                if not transkun_done:
                    source_kind = "audio_vocal_cover"
                    _safe_update_request(
                        req.request_id,
                        args.dry_run,
                        status="converting",
                        source_kind=source_kind,
                        stage_message="Fetching source audio…",
                    )
                    audio_match: dict[str, Any] = {}
                    full_wav, found_title, found_artist, src_url = _fetch_audio_ytdlp(
                        req, work_dir, match_out=audio_match
                    )
                    source_match = audio_match or {
                        "url": src_url,
                        "title": found_title,
                        "channel": found_artist,
                        "score": None,
                    }
                    matched_title_raw = str(source_match.get("title") or found_title)
                    matched_display = _truncate_display(matched_title_raw, 60)
                    title = req.song_title.strip() or title_hint or _strip_query_noise(found_title)
                    artist = artist_hint or found_artist

                    is_solo_piano_audio = (
                        _detect_solo_piano_request(req.notes)
                        or _title_looks_like_solo_piano(matched_title_raw)
                        or _title_looks_like_solo_piano(found_title)
                        or (
                            not _detect_full_band_request(req.notes)
                            and _title_looks_like_solo_piano(req.query)
                        )
                    )
                    if is_solo_piano_audio:
                        source_kind = "solo_piano_transcription"
                        _safe_update_request(
                            req.request_id,
                            args.dry_run,
                            status="converting",
                            source_kind=source_kind,
                            stage_message=(f"Transcribing solo piano cover: {matched_display}…"),
                        )
                        (
                            arr,
                            mel_stem,
                            acc_stem,
                            lead_only,
                            mel_keys,
                            dbl_keys,
                            arr_stats,
                        ) = _build_transkun_arrangement(
                            full_wav=full_wav,
                            title=title,
                            artist=artist,
                            source_url=src_url,
                            max_duration_sec=args.max_duration,
                            work_dir=work_dir,
                            device=device,
                        )
                        subtitle = f"{artist} · Solo Piano Transcription (transkun v2)"
                        description = (
                            f"Solo piano transcription via transkun v2 hand-split with piano-cover "
                            f"({arr_stats['final_notes']} notes, {arr_stats['pedal_events']} CC64 "
                            f"pedal events, max_span=12), sourced from {matched_display} "
                            f"and re-synthesized on studio concert grand piano "
                            f"(Accurate-Salamander SFZ / grand piano)."
                        )
                        style = ArrangementStyle.VIRTUOSO
                        difficulty = Difficulty.ADVANCED
                        target_lead_db = 2.5
                    else:

                        def _report_convert_stage(msg: str) -> None:
                            _safe_update_request(
                                req.request_id,
                                args.dry_run,
                                status="converting",
                                source_kind=source_kind,
                                stage_message=msg,
                            )

                        used_roformer = False
                        bp_path = Path(args.blueprint).expanduser() if args.blueprint else None
                        cp_path = (
                            Path(args.cleanup_patch).expanduser() if args.cleanup_patch else None
                        )
                        if args.vocal_engine != "demucs":
                            try:
                                (
                                    arr,
                                    mel_stem,
                                    acc_stem,
                                    lead_only,
                                    mel_keys,
                                    dbl_keys,
                                    arr_stats,
                                ) = _build_locked_vocal_arrangement(
                                    full_wav=full_wav,
                                    title=title,
                                    artist=artist,
                                    source_url=src_url,
                                    max_duration_sec=args.max_duration,
                                    work_dir=work_dir,
                                    device=device,
                                    blueprint_path=bp_path,
                                    cleanup_patch_path=cp_path,
                                    neural_express=bool(args.neural_express),
                                    on_stage=_report_convert_stage,
                                )
                                used_roformer = True
                                subtitle = f"{artist} · Locked-Vocal Piano Cover"
                                description = (
                                    f"Vocal-forward piano cover of {title} ({arr.key_signature}, "
                                    f"{arr.tempo_bpm:.0f} BPM). Isolates a dry lead vocal via 3-stage "
                                    f"RoFormer cascade + SwiftF0/torchfcpe, composes melody-aware "
                                    f"accompaniment ({arr_stats.get('vocal_clearance_eq_pct', 100)}% "
                                    f"3-st clearance), and applies KTH expressive timing/pedaling."
                                )
                                style = ArrangementStyle.BALLAD
                                difficulty = Difficulty.ADVANCED
                                target_lead_db = TARGET_VOCAL_LEAD_DB_AUDIO
                            except Exception as exc:
                                if args.vocal_engine == "roformer":
                                    raise
                                print(
                                    f"[WARN] RoFormer locked-vocal pipeline failed ({exc}); "
                                    f"falling back to Demucs + Pop2Piano."
                                )

                        if not used_roformer:
                            _report_convert_stage("Separating vocal & instrumental stems (Demucs)…")
                            vocals_wav, bass_wav, backing_wav = _separate_stems_demucs(
                                full_wav, work_dir, device
                            )
                            (
                                arr,
                                mel_stem,
                                acc_stem,
                                lead_only,
                                mel_keys,
                                dbl_keys,
                                arr_stats,
                            ) = _build_vocal_cover_arrangement(
                                full_wav=full_wav,
                                vocals_wav=vocals_wav,
                                bass_wav=bass_wav,
                                backing_wav=backing_wav,
                                req=req,
                                title=title,
                                artist=artist,
                                source_url=src_url,
                                composers=composers,
                                max_duration_sec=args.max_duration,
                                work_dir=work_dir,
                                device=device,
                                on_stage=_report_convert_stage,
                            )
                            subtitle = f"{artist} · Vocal-Forward Piano Cover"
                            description = (
                                f"Vocal-forward piano cover of {title} ({arr.key_signature}, "
                                f"{arr.tempo_bpm:.0f} BPM). Extracts the sung lead melody via demucs + "
                                f"torchfcpe (vel 102–124) above a lush Pop2Piano {arr_stats.get('composer', 'composer1')} "
                                f"accompaniment (vel 38–68, {arr_stats.get('vocal_clearance_eq_pct', 99)}% "
                                f"unmasked clearance), rendered as separate EQ/reverb solo-piano stems."
                            )
                            style = ArrangementStyle.BALLAD
                            difficulty = Difficulty.ADVANCED
                            target_lead_db = TARGET_VOCAL_LEAD_DB_AUDIO

            def _report_render_stage(msg: str) -> None:
                _safe_update_request(
                    req.request_id,
                    args.dry_run,
                    status="converting",
                    source_kind=source_kind,
                    song_title=title,
                    artist=artist_hint or arr.metadata.artist,
                    stage_message=msg,
                )

            manifest, render_stats = _render_bundle(
                track_id=track_id,
                title=title,
                subtitle=subtitle,
                style=style,
                difficulty=difficulty,
                description=description,
                arr=arr,
                melody_stem_notes=mel_stem,
                accomp_stem_notes=acc_stem,
                lead_only_notes=lead_only,
                melody_key_set=mel_keys,
                double_key_set=dbl_keys,
                target_lead_db=target_lead_db,
                media_dir=media_dir,
                video_preset=args.video_preset,
                video_backend=args.video_backend,
                on_stage=_report_render_stage,
            )

        result_payload = {
            "track_id": track_id,
            "source_kind": source_kind,
            "source_match": source_match,
            "media_dir": str(media_dir),
            "manifest": manifest,
            "arrangement_stats": arr_stats,
            "render_stats": render_stats,
            "uploaded": False,
        }

        if not args.dry_run and req.request_id:
            _safe_update_request(
                req.request_id,
                False,
                status="uploading",
                source_kind=source_kind,
                track_id=track_id,
                stage_message="Uploading track bundle to Cloudflare R2…",
            )
            upload_res = cf_api.upload_track_bundle(track_id, media_dir, manifest)
            result_payload["uploaded"] = True
            result_payload["upload_bytes"] = upload_res["bytes_total"]
            _safe_update_request(
                req.request_id,
                False,
                status="completed",
                source_kind=source_kind,
                track_id=track_id,
                song_title=title,
                artist=artist_hint or arr.metadata.artist,
                stage_message="Published and ready to play.",
                completed_at=_now_iso(),
            )

        (media_dir / "result.json").write_text(
            json.dumps(result_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"[DONE] {track_id} ({source_kind}) dir={media_dir} uploaded={result_payload['uploaded']}"
        )
        print(f"  Arrangement: {json.dumps(arr_stats)}")
        print(f"  Render: {json.dumps(render_stats)}")
        return 0
    except Exception as exc:
        err_msg = str(exc).strip()[:300] or exc.__class__.__name__
        print(
            f"[ERROR] Fulfillment failed for {req.request_id or req.query}: {err_msg}",
            file=sys.stderr,
        )
        _safe_update_request(
            req.request_id,
            args.dry_run,
            status="failed",
            error_message=err_msg,
            stage_message="Conversion failed.",
            completed_at=_now_iso(),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
