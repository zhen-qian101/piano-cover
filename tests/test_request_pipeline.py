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


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_fulfill_module():
    return _load_module("fulfill_request_mod", FULFILL_PATH)


@pytest.fixture(scope="module")
def fulfill():
    return _load_fulfill_module()


@pytest.fixture(scope="module")
def daemon():
    return _load_module("request_daemon_mod", REPO_ROOT / "scripts" / "request_daemon.py")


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


def test_strip_query_noise_and_split_queries(fulfill):
    assert fulfill._normalize_search_text("周杰倫") == fulfill._normalize_search_text("周杰伦")
    assert (
        fulfill._strip_query_noise("I Do - 周杰伦Jay Chou [Piano Sheet]") == "I Do - 周杰伦Jay Chou"
    )
    assert fulfill._strip_query_noise("I DO Jay Chou piano") == "I DO Jay Chou"
    assert fulfill._strip_query_noise("晚风 (Official MV)") == "晚风"

    assert fulfill._split_query_title_artist("I DO 周杰伦", "") == ("I DO", "周杰伦")
    assert fulfill._split_query_title_artist("I Do - 周杰伦Jay Chou [Piano Sheet]", "") == (
        "I Do",
        "周杰伦Jay Chou",
    )
    assert fulfill._split_query_title_artist("I DO Jay Chou piano", "") == ("I DO Jay Chou", "")
    assert fulfill._split_query_title_artist("周杰伦《I Do》", "") == ("I Do", "周杰伦")


def test_score_solo_piano_candidate_short_title_i_do(fulfill):
    genuine_1 = {
        "title": "【Piano Cover】Jay Chou 周杰倫 - I Do｜【太陽之子】專輯新歌｜高還原純鋼琴版",
        "channel": "Nice piano sheets",
        "duration": 226,
    }
    genuine_2 = {
        "title": "I Do - 周杰伦 Jay Chou [Piano Cover]",
        "channel": "Piano Mood",
        "duration": 218,
    }
    genuine_3 = {
        "title": "周杰倫 I DO (Piano Cover)",
        "channel": "Audrey You",
        "duration": 219,
    }
    wrong_jay_1 = {
        "title": "晴天 - 周杰倫 Jay Chou [Piano Cover]",
        "channel": "山姆丘 SamChiu piano",
        "duration": 265,
    }
    wrong_jay_2 = {
        "title": "告白氣球 - 周杰倫 Jay Chou [Piano Sheet]",
        "channel": "gtspiano",
        "duration": 215,
    }
    wrong_artist = {
        "title": "I Do - Colbie Caillat (Piano Cover)",
        "channel": "Keys Studio",
        "duration": 180,
    }
    backing_track = {
        "title": "周杰倫《I Do》- 伴奏 Piano Cover",
        "channel": "P.H. Lin Studio",
        "duration": 217,
    }
    long_tutorial = {
        "title": "周杰倫-I DO 鋼琴譜三個版本 Easy Intermediate Advanced",
        "channel": "Maggi Piano",
        "duration": 483,
    }

    for q in ("I DO 周杰伦", "I DO Jay Chou piano", "I Do - 周杰伦Jay Chou [Piano Sheet]"):
        t_hint, a_hint = fulfill._split_query_title_artist(q, "")
        s1 = fulfill._score_solo_piano_candidate(genuine_1, t_hint, a_hint)
        s2 = fulfill._score_solo_piano_candidate(genuine_2, t_hint, a_hint)
        assert s1 is not None and s1 >= 6.0
        assert s2 is not None and s2 >= 6.0
        assert fulfill._score_solo_piano_candidate(wrong_jay_1, t_hint, a_hint) is None
        assert fulfill._score_solo_piano_candidate(wrong_jay_2, t_hint, a_hint) is None
        assert fulfill._score_solo_piano_candidate(long_tutorial, t_hint, a_hint) is None
        if a_hint:
            assert fulfill._score_solo_piano_candidate(genuine_3, t_hint, a_hint) is not None
            assert fulfill._score_solo_piano_candidate(wrong_artist, t_hint, a_hint) is None
        s_back = fulfill._score_solo_piano_candidate(backing_track, t_hint, a_hint)
        assert s_back is None or s_back < s1


def test_build_yt_search_queries_quotes_only_separated_title(fulfill):
    assert fulfill._build_yt_search_queries("I Do", "周杰伦", "piano cover") == [
        '"I Do" 周杰伦 piano cover',
        "I Do 周杰伦 piano cover",
    ]
    assert fulfill._build_yt_search_queries("I DO Jay Chou", "", "piano cover") == [
        "I DO Jay Chou piano cover"
    ]


def test_search_github_sheet_offline(fulfill, monkeypatch, tmp_path):
    import json

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self, *_args) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            pass

    def fake_urlopen(req, timeout=10):
        url = req.full_url
        if "api.github.com/search/repositories" in url:
            return _FakeResp(
                json.dumps(
                    {
                        "items": [
                            {
                                "full_name": "alice/piano-scores",
                                "default_branch": "main",
                                "size": 1200,
                            }
                        ]
                    }
                ).encode("utf-8")
            )
        if "/git/trees/main" in url:
            return _FakeResp(
                json.dumps(
                    {
                        "tree": [
                            {"type": "blob", "path": "tests/fixture_nocturne.musicxml"},
                            {"type": "blob", "path": "chopin/unrelated_waltz.mid"},
                            {"type": "blob", "path": "jay_chou/I_Do.musicxml"},
                        ]
                    }
                ).encode("utf-8")
            )
        raise AssertionError(f"Unexpected URL: {url}")

    downloaded_urls: list[str] = []

    def fake_download(url: str, dest_dir: Path) -> Path:
        downloaded_urls.append(url)
        out = dest_dir / "I_Do.musicxml"
        out.write_text("<score-partwise/>", encoding="utf-8")
        return out

    monkeypatch.setattr(fulfill.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(fulfill, "_download_sheet_url", fake_download)

    hit = fulfill._search_github_sheet("I Do - Jay Chou", "", tmp_path)
    assert hit is not None
    path, raw_url = hit
    assert path.name == "I_Do.musicxml"
    assert (
        raw_url
        == "https://raw.githubusercontent.com/alice/piano-scores/main/jay_chou/I_Do.musicxml"
    )
    assert downloaded_urls == [raw_url]

    # Non-matching query must NOT download unrelated_waltz.mid
    downloaded_urls.clear()
    miss = fulfill._search_github_sheet("Totally Different Song - Bob", "", tmp_path)
    assert miss is None
    assert downloaded_urls == []


def test_request_daemon_agy_settings_and_prompt(daemon):
    settings = daemon.build_agy_settings()
    allow = settings["permissions"]["allow"]
    deny = settings["permissions"]["deny"]

    assert "read_url(*)" in allow
    assert "command(curl)" in allow
    assert "command(file)" in allow
    assert "command(python scripts/fulfill_request.py)" in allow
    assert "command(python3 scripts/fulfill_request.py)" in allow
    assert "unsandboxed(*)" not in deny
    assert "read_file(.env)" in deny
    assert "write_file(src/**)" in deny
    assert "write_file(web/**)" in deny
    assert "write_file(scripts/**)" in deny
    assert "command(rm -rf)" in deny
    assert "command(sudo)" in deny

    prompt = daemon.build_agy_prompt(
        {
            "id": "req_abc123",
            "query": "I Do - 周杰伦",
            "artist": "",
            "source_url": "",
            "notes": "",
            "sheet_only": False,
        }
    )
    assert "outputs/requests/req_abc123/sheet.<ext>" in prompt
    assert "/tmp/pc_sheet_" not in prompt
    assert "python -c" in prompt  # explicit shell-hygiene rule warning


def test_fulfill_musicxml_validation_live_filters_and_midi_pedals(fulfill, tmp_path) -> None:
    import pretty_midi

    # MusicXML payload guard rejects non-XML content.
    with pytest.raises(ValueError, match="valid MusicXML"):
        fulfill._validate_sheet_payload(
            b"plain text not xml",
            "application/xml",
            ".musicxml",
            "https://example.com/score.musicxml",
        )
    fulfill._validate_sheet_payload(
        b'<?xml version="1.0"?><score-partwise/>',
        "application/xml",
        ".musicxml",
        "https://example.com/score.musicxml",
    )

    # Pure CJK query skips Mutopia immediately without network.
    assert fulfill._search_mutopia_sheet("寒鸦少年", "华晨宇", tmp_path) is None

    # Live concert / fancam candidates are penalized/rejected.
    live_cand = {
        "title": "寒鸦少年 华晨宇 演唱会 现场版 fancam",
        "channel": "Fan Channel",
        "duration": 260,
    }
    assert fulfill._score_solo_piano_candidate(live_cand, "寒鸦少年", "华晨宇") is None

    # Real CC64 sustain pedals are extracted from MIDI scores.
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=0.0, end=2.0))
    inst.control_changes.append(pretty_midi.ControlChange(number=64, value=115, time=0.1))
    inst.control_changes.append(pretty_midi.ControlChange(number=64, value=0, time=1.5))
    pm.instruments.append(inst)
    mid_path = tmp_path / "pedaled.mid"
    pm.write(str(mid_path))

    pedals = fulfill._extract_midi_cc64_pedals(
        mid_path, shift_sec=0.35, limit_sec=10.0, total_end=3.0
    )
    assert len(pedals) == 1
    assert pedals[0].start == pytest.approx(0.45, abs=1e-2)
    assert pedals[0].end == pytest.approx(1.85, abs=1e-2)
    assert pedals[0].value == 115


def test_request_daemon_duration_parser_url_helpers_and_hardened_settings(daemon) -> None:
    assert daemon._parse_duration_seconds("25m") == 1500
    assert daemon._parse_duration_seconds("1500") == 1500
    assert daemon._parse_duration_seconds("1h30m") == 5400
    assert daemon._parse_duration_seconds("not-a-duration", default_sec=900) == 900

    assert daemon._is_youtube_url("https://www.youtube.com/watch?v=abc123")
    assert daemon._is_youtube_url("https://youtu.be/abc123")
    assert not daemon._is_youtube_url("https://example.com/song.mid")
    assert daemon._is_direct_sheet_url("https://example.com/chopin.musicxml")
    assert not daemon._is_direct_sheet_url("https://www.youtube.com/watch?v=abc123")

    settings = daemon.build_agy_settings()
    allow = settings["permissions"]["allow"]
    deny = settings["permissions"]["deny"]
    assert "command(mkdir)" in allow
    assert "command(rg)" in allow
    assert "read_file(.env.*)" in deny
    assert "read_file(.spotify_cache)" in deny

    yt_prompt = daemon.build_agy_prompt(
        {
            "id": "req_yt01",
            "query": "I Do",
            "artist": "Jay Chou",
            "source_url": "https://www.youtube.com/watch?v=TEux52VXPk0",
            "notes": "",
            "sheet_only": False,
        }
    )
    assert "--from-audio" in yt_prompt


def test_cloudflare_api_manifest_validation_clamping_and_prevalidation(
    monkeypatch, tmp_path
) -> None:
    cf_api = _load_module("cloudflare_api_mod", REPO_ROOT / "scripts" / "cloudflare_api.py")

    valid_manifest = {
        "id": "test-track-01",
        "title": "Test Track",
        "subtitle": "Artist · Sheet",
        "style": "ballad",
        "difficulty": "intermediate",
        "tempo_bpm": 100.0,
        "key_signature": "Bb",
        "time_signature": "4/4",
        "duration_sec": 60.0,
        "audio_url": "/media/test-track-01/test-track-01.mp3",
        "video_url": "/media/test-track-01/test-track-01.mp4",
        "poster_url": "/media/test-track-01/poster.png",
        "midi_url": "/media/test-track-01/test-track-01.mid",
        "musicxml_url": "/media/test-track-01/test-track-01.musicxml",
        "pdf_url": "/media/test-track-01/test-track-01.pdf",
        "svg_urls": ["/media/test-track-01/test-track-01_page_1.svg"],
        "rh_notes": 10,
        "lh_notes": 12,
        "description": "Offline validation test.",
    }
    assert cf_api.validate_track_manifest(valid_manifest) == valid_manifest

    with pytest.raises(ValueError, match="tempo_bpm"):
        cf_api.validate_track_manifest({**valid_manifest, "tempo_bpm": True})
    with pytest.raises(ValueError, match="rh_notes"):
        cf_api.validate_track_manifest({**valid_manifest, "rh_notes": -1})
    with pytest.raises(ValueError, match="title"):
        cf_api.validate_track_manifest({**valid_manifest, "title": "   "})

    # update_request clamps long strings cleanly before sending PATCH.
    sent_bodies: list[dict] = []

    def fake_request(method, path, *, body=None, **_kw):
        import json

        if method == "PATCH" and body is not None:
            sent_bodies.append(json.loads(body.decode("utf-8")))
            return 200, b'{"request": {"id": "req_1"}}'
        if method == "GET" and path.startswith("/api/admin/requests/"):
            raise cf_api.CloudflareAPIError("method not allowed", status_code=405)
        if method == "GET" and path == "/api/requests":
            return 200, b'{"requests": [{"id": "req_1", "status": "completed"}]}'
        raise AssertionError(f"Unexpected request: {method} {path}")

    monkeypatch.setattr(cf_api, "_request", fake_request)
    cf_api.update_request("req_1", song_title="A" * 260, stage_message="B" * 500)
    assert len(sent_bodies[0]["song_title"]) == 200
    assert len(sent_bodies[0]["stage_message"]) == 400

    # get_request falls back to list_requests on 405 (pre-deploy compatibility).
    row = cf_api.get_request("req_1")
    assert row is not None and row["status"] == "completed"

    # upload_track_bundle pre-validates empty/missing local files BEFORE uploading anything.
    uploads_attempted: list[str] = []
    monkeypatch.setattr(
        cf_api,
        "upload_media_file",
        lambda *_a, **_kw: uploads_attempted.append("called") or {},
    )
    (tmp_path / "test-track-01.mp3").write_bytes(b"mp3data")
    (tmp_path / "test-track-01.mp4").write_bytes(b"")  # empty -> must fail pre-validation
    for fname in (
        "poster.png",
        "test-track-01.mid",
        "test-track-01.musicxml",
        "test-track-01.pdf",
        "test-track-01_page_1.svg",
    ):
        (tmp_path / fname).write_bytes(b"ok")
    with pytest.raises(ValueError, match="empty"):
        cf_api.upload_track_bundle("test-track-01", tmp_path, valid_manifest)
    assert uploads_attempted == []
