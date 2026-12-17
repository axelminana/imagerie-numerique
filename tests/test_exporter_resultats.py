"""Tests de la copie des résultats dans resultats/."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import exporter_resultats as er  # noqa: E402


def make_zone(root, name):
    zone = root / "data" / name
    (zone / config.EXAMPLES_DIR).mkdir(parents=True)
    for file in (config.REPORT_FILE, config.METADATA_FILE, config.DETECTIONS_FILE):
        (zone / file).write_text("x\n", encoding="utf-8")
    (zone / config.EXAMPLES_DIR / "1.jpg").write_bytes(b"jpg")
    (zone / "images").mkdir()
    (zone / "images" / "1.jpg").write_bytes(b"jpg")          # ne doit pas être copiée
    return zone


def test_export(tmp_path):
    zone = make_zone(tmp_path, "z1")
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "stats.csv").write_text("x\n", encoding="utf-8")
    out = tmp_path / "resultats"
    out.mkdir()
    (out / "README.md").write_text("à garder", encoding="utf-8")
    (out / "figures").mkdir()
    (out / "figures" / "ancien.png").write_bytes(b"png")      # résultat périmé

    er.export([zone], tmp_path / "figures", tmp_path / "evaluation", out)

    assert (out / "zones" / "z1" / config.REPORT_FILE).exists()
    assert (out / "zones" / "z1" / config.EXAMPLES_DIR / "1.jpg").exists()
    assert not (out / "zones" / "z1" / "images").exists()
    assert (out / "figures" / "stats.csv").exists()
    assert not (out / "figures" / "ancien.png").exists()
    assert (out / "README.md").read_text(encoding="utf-8") == "à garder"


def test_zone_sans_rapport(tmp_path):
    zone = tmp_path / "data" / "vide"
    zone.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="main.py"):
        er.export([zone], tmp_path / "f", tmp_path / "e", tmp_path / "resultats")
