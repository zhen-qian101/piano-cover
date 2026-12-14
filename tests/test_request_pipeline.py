"""Offline unit tests for request fulfillment helpers and OMR recognizer."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from piano_cover.omr import recognizer

REPO_ROOT = Path(__file__).resolve().parent.parent
FULFILL_PATH = REPO_ROOT / "scripts" / "fulfill_request.py"


def _load_fulfill_module():
    spec = importlib.util.spec_from_file_location("fulfill_request_mod", FULFILL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fulfill():
    return _load_fulfill_module()


def test_tokenize_cjk_traditional_and_simplified(fulfill):
    simp = fulfill._tokenize("寒鸦少年 华晨宇 钢琴版")
    trad = fulfill._tokenize("寒鴉少年 華晨宇 鋼琴翻奏")

    assert "寒鸦" in simp and "寒鸦" in trad
    assert "少年" in simp and "少年" in trad
    assert "华晨" in simp and "华晨" in trad
    assert "晨宇" in simp and "晨宇" in trad
    assert "钢琴" in simp and "钢琴" in trad
    assert "piano" not in simp


def test_score_solo_piano_candidate_prefers_clean_cover(fulfill):
    clean_cover = {
        "title": "Piano Cover 华晨宇 - 寒鸦少年《斗破苍穹》主题曲",
        "channel": "EQiAN_music",
        "duration": 307,
    }
    trad_cover = {
        "title": "寒鴉少年 《鬥破蒼穹》主題曲 - 華晨宇 Hua Chen Yu 鋼琴翻奏 piano covered by hitomi",
        "channel": "熙朵彌Hitomi",
        "duration": 282,
    }
    mashup = {
        "title": "改编版&钢琴版《寒鸦少年+异类+我管你》",
        "channel": "m j",
        "duration": 202,
    }
    wrong_song = {
        "title": "煙火裡的塵埃【Piano Cover】( 華晨宇 )",
        "channel": "Yudan730",
        "duration": 323,
    }
    commentary = {
        "title": "“华晨宇的《寒鸦少年》有什么特别之处？”",
        "channel": "悦耳音乐",
        "duration": 80,
    }

    s_clean = fulfill._score_solo_piano_candidate(clean_cover, "寒鸦少年", "华晨宇")
    s_trad = fulfill._score_solo_piano_candidate(trad_cover, "寒鸦少年", "华晨宇")
    s_mashup = fulfill._score_solo_piano_candidate(mashup, "寒鸦少年", "华晨宇")
    s_wrong = fulfill._score_solo_piano_candidate(wrong_song, "寒鸦少年", "华晨宇")
    s_comment = fulfill._score_solo_piano_candidate(commentary, "寒鸦少年", "华晨宇")

    assert s_clean is not None and s_clean >= 6.0
    assert s_trad is not None and s_trad >= 6.0
    assert s_mashup is None or s_mashup < s_clean
    assert s_wrong is None
    assert s_comment is None


def test_sheet_only_fails_without_audio_download(fulfill, monkeypatch, tmp_path):
    called = {"solo": False, "audio": False}

    monkeypatch.setattr(fulfill, "_resolve_sheet_input", lambda *args, **kwargs: None)

    def fail_solo(*args, **kwargs):
        called["solo"] = True
        raise AssertionError("solo piano search should not run in sheet-only mode")

    def fail_audio(*args, **kwargs):
        called["audio"] = True
        raise AssertionError("audio fallback should not run in sheet-only mode")

    monkeypatch.setattr(fulfill, "_fetch_solo_piano_cover_ytdlp", fail_solo)
    monkeypatch.setattr(fulfill, "_fetch_audio_ytdlp", fail_audio)

    rc = fulfill.main(
        [
            "--query",
            "寒鸦少年 - 华晨宇",
            "--sheet-only",
            "--dry-run",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 1
    assert called == {"solo": False, "audio": False}


def test_validate_sheet_payload_rejects_html_and_bad_magic(fulfill):
    with pytest.raises(ValueError, match="HTML"):
        fulfill._validate_sheet_payload(
            b"<!DOCTYPE html><html><body>captcha</body></html>",
            "text/html",
            ".pdf",
            "https://example.com/score.pdf",
        )

    with pytest.raises(ValueError, match="valid PDF"):
        fulfill._validate_sheet_payload(
            b"NOT-A-PDF-HEADER",
            "application/pdf",
            ".pdf",
            "https://example.com/score.pdf",
        )

    # Valid minimal magic prefixes pass.
    fulfill._validate_sheet_payload(
        b"%PDF-1.7\n...",
        "application/pdf",
        ".pdf",
        "https://example.com/score.pdf",
    )
    fulfill._validate_sheet_payload(
        b"MThd\x00\x00\x00\x06",
        "audio/midi",
        ".mid",
        "https://example.com/score.mid",
    )


def test_recognizer_max_pages_and_bin_fallback(monkeypatch, tmp_path):
    class FakeImage:
        def save(self, path: Path) -> None:
            path.write_bytes(b"\x89PNG\r\n\x1a\n")

    class FakeBitmap:
        def to_pil(self) -> FakeImage:
            return FakeImage()

    class FakePage:
        def render(self, scale: float) -> FakeBitmap:
            return FakeBitmap()

    class FakeDoc:
        def __init__(self, _path: str) -> None:
            self.pages = [FakePage() for _ in range(12)]

        def __len__(self) -> int:
            return len(self.pages)

        def __getitem__(self, idx: int) -> FakePage:
            return self.pages[idx]

        def close(self) -> None:
            pass

    fake_pdfium = types.SimpleNamespace(PdfDocument=FakeDoc)
    monkeypatch.setitem(sys.modules, "pypdfium2", fake_pdfium)

    pdf_file = tmp_path / "score.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")

    pages = recognizer.rasterize_pdf(pdf_file, tmp_path / "pages", max_pages=3)
    assert len(pages) == 3
    assert all(p.exists() for p in pages)

    # Verify _resolve_omr_bin falls back to sys.executable parent dir when PATH misses it.
    fake_bin_dir = tmp_path / "fake_env_bin"
    fake_bin_dir.mkdir()
    fake_homr = fake_bin_dir / "homr"
    fake_homr.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(recognizer.shutil, "which", lambda _name: None)
    monkeypatch.setattr(recognizer.sys, "executable", str(fake_bin_dir / "python"))
    assert recognizer._resolve_omr_bin("homr") == str(fake_homr)
