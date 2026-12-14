"""CLI smoke tests via Typer CliRunner."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from piano_cover.cli import app

runner = CliRunner()


def test_cli_styles() -> None:
    res = runner.invoke(app, ["styles"])
    assert res.exit_code == 0
    assert "ballad" in res.stdout
    assert "virtuoso" in res.stdout
    assert "composer1" in res.stdout


def test_cli_doctor() -> None:
    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0
    assert "Python" in res.stdout
    assert "music21" in res.stdout
    assert "verovio" in res.stdout
    assert "symusic" in res.stdout


def test_cli_convert_lead_sheet(lead_sheet_musicxml: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    res = runner.invoke(
        app,
        [
            "convert",
            str(lead_sheet_musicxml),
            "-o",
            str(out_dir),
            "--style",
            "classical",
            "--audio-backend",
            "additive",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert "Piano Cover Ready" in res.stdout
    assert list(out_dir.glob("*.mid"))
    assert list(out_dir.glob("*.wav"))
    assert list(out_dir.glob("*.musicxml"))
    assert list(out_dir.glob("*.svg"))
    assert list(out_dir.glob("*.pdf"))
