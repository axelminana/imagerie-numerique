"""Tests de l'évaluation sur le jeu annoté, avec des zones simulées.

Lancer : python -m pytest tests/test_evaluate.py -v
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import evaluate  # noqa: E402


def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})
    return path


def annotation(image_id, split="test", keep="oui", annotateur="A", **counts):
    row = {"image_id": image_id, "split": split, "keep": keep, "annotateur": annotateur}
    if keep == "oui":
        row.update({c: counts.get(c, 0) for c in evaluate.COUNT_COLUMNS})
    return row


@pytest.fixture
def annotations(tmp_path):
    rows = [
        annotation("1", pietons=2, vehicules_legers=1, stationnes=3),
        annotation("2", pietons=0, vehicules_legers=2),
        annotation("3", keep="non"),
        annotation("4", pietons=4, stationnes=1),
        annotation("4", annotateur="B", pietons=6, stationnes=1),     # double
        annotation("5", split="reglage", pietons=9),
    ]
    return write_csv(tmp_path / "annotations.csv", config.ANNOTATION_COLUMNS, rows)


def make_zone(root, keep, detections, report_counts, variants=None):
    """Zone simulée : filter.csv, detections.csv, report.csv (et filter_variants.csv)."""
    zone = root / "zone"
    zone.mkdir()
    write_csv(zone / config.FILTER_FILE, config.FILTER_COLUMNS,
              [{"image_id": i, "method": "clip", "keep": k} for i, k in keep.items()])
    write_csv(zone / config.DETECTIONS_FILE, config.DETECTION_COLUMNS, detections)
    write_csv(zone / config.REPORT_FILE, config.REPORT_COLUMNS,
              [{"image": f"{i}.jpg", **{c: counts.get(c, 0) for c in config.CATEGORIES}}
               for i, counts in report_counts.items()])
    if variants is not None:
        from filtering import VARIANT_COLUMNS
        write_csv(zone / config.FILTER_VARIANTS_FILE, VARIANT_COLUMNS, variants)
    return zone


def vehicle(image_id, category="vehicules_legers", parked=False, rider=False):
    return {"image_id": image_id, "category": category, "is_rider": rider,
            "parked": parked, "parked_method": "geometry"}


# ---------------------------------------------------------------------------
# Lecture du jeu annoté
# ---------------------------------------------------------------------------
def test_doubles_fusionnes_et_partie(annotations):
    table = evaluate.load_annotations(annotations, "test")
    assert list(table.index) == ["1", "2", "3", "4"]             # l'image 5 est en réglage
    assert table.loc["4", "pietons"] == 5                        # moyenne de 4 et 6
    assert table.loc["4", "n_annotateurs"] == 2
    assert not table.loc["3", "keep"] and np.isnan(table.loc["3", "pietons"])


def test_egalite_garde_l_image(tmp_path):
    path = write_csv(tmp_path / "a.csv", config.ANNOTATION_COLUMNS,
                     [annotation("1", pietons=3), annotation("1", keep="non", annotateur="B")])
    table = evaluate.load_annotations(path)
    assert table.loc["1", "keep"] and table.loc["1", "pietons"] == 3


def test_identifiant_excel_refuse(tmp_path):
    path = write_csv(tmp_path / "a.csv", config.ANNOTATION_COLUMNS, [annotation("6,13064E+15")])
    with pytest.raises(RuntimeError, match="notation scientifique"):
        evaluate.load_annotations(path)


def test_accord_annotateurs(annotations):
    agreement = evaluate.annotator_agreement(annotations).set_index("mesure")
    assert agreement.loc["keep", "accord"] == 1
    assert agreement.loc["pietons", "ecart_moyen"] == 2
    assert agreement.loc["stationnes", "accord"] == 1


# ---------------------------------------------------------------------------
# Filtre
# ---------------------------------------------------------------------------
def test_mesures_binaires():
    m = evaluate.binary_metrics(pd.Series([True, True, False, True]),
                                pd.Series([True, False, False, False]))
    assert (m["vrais_gardes"], m["faux_gardes"], m["vrais_rejets"]) == (1, 2, 1)
    assert m["precision"] == pytest.approx(1 / 3) and m["rappel"] == 1
    assert m["specificite"] == pytest.approx(1 / 3)


def test_evaluate_filter(tmp_path, annotations):
    zone = make_zone(tmp_path, {"1": True, "2": False, "3": False, "4": True, "9": True}, [], {})
    m = evaluate.evaluate_filter(zone / config.FILTER_FILE, annotations, "test")
    # images 1 à 4 seulement (9 n'est pas annotée, 5 est en réglage)
    assert m["n_images"] == 4 and m["faux_rejets"] == 1 and m["vrais_rejets"] == 1
    assert m["precision"] == 1 and m["rappel"] == pytest.approx(2 / 3)


def test_variantes(tmp_path, annotations):
    variants = [{"image_id": "1", "blip2_q0": "yes", "blip2_reject": "no", "clip_score": 0.9},
                {"image_id": "2", "blip2_q0": "yes", "blip2_reject": "yes", "clip_score": 0.6},
                {"image_id": "3", "blip2_q0": "yes", "blip2_reject": "yes", "clip_score": 0.3},
                {"image_id": "4", "blip2_q0": "no", "blip2_reject": "no", "clip_score": 0.8}]
    zone = make_zone(tmp_path, {}, [], {}, variants)
    table = evaluate.evaluate_variants(zone / config.FILTER_VARIANTS_FILE, annotations, "test")
    table = table.set_index("variante")
    assert table.loc["blip2_q0", "rappel"] == pytest.approx(2 / 3)
    assert table.loc["blip2_q0 + rejet", "vrais_rejets"] == 1
    assert table.loc["clip >= 0.50", "f1"] == 1                  # seuil qui sépare tout
    assert table.loc["clip >= 0.95", "rappel"] == 0


# ---------------------------------------------------------------------------
# Comptes et stationnés
# ---------------------------------------------------------------------------
def test_evaluate_counts(tmp_path, annotations):
    report = {"1": {"pietons": 2, "vehicules_legers": 4},       # 3 voitures de trop
              "2": {"vehicules_legers": 2},
              "3": {"pietons": 1}}                               # rejetée par les annotateurs
    zone = make_zone(tmp_path, {}, [], report)
    errors = evaluate.evaluate_counts(zone / config.REPORT_FILE, annotations, "test")
    errors = errors.set_index("categorie")
    # images 1 et 2 seulement : 4 n'est pas dans le rapport, 3 est à rejeter
    assert errors.loc["pietons", "n_images"] == 2
    assert errors.loc["vehicules_legers", "total_annote"] == 3
    assert errors.loc["vehicules_legers", "total_predit"] == 6
    assert errors.loc["vehicules_legers", "biais"] == 1.5
    assert errors.loc["vehicules_legers", "ecart_total"] == 1
    assert errors.loc["pietons", "part_annotee"] == pytest.approx(2 / 5)
    assert errors.loc["pietons", "part_predite"] == pytest.approx(2 / 8)


def test_evaluate_parked(tmp_path, annotations):
    detections = [vehicle("1", parked=True), vehicle("1", parked=True), vehicle("1"),
                  vehicle("1", category="deux_roues", rider=True),     # conducteur ignoré
                  {"image_id": "1", "category": "pietons", "is_rider": False,
                   "parked": "", "parked_method": ""},
                  vehicle("2"), vehicle("2")]
    keep = {"1": True, "2": True, "3": True, "4": True}
    zone = make_zone(tmp_path, keep, detections, {})
    m = evaluate.evaluate_parked(zone / config.DETECTIONS_FILE, annotations, "test")
    assert m["n_images"] == 3                                    # 1, 2 et 4 (4 sans détection)
    assert m["stationnes_annotes"] == 4 and m["stationnes_predits"] == 2
    assert m["vehicules_annotes"] == 7 and m["vehicules_predits"] == 5
    assert m["methode"] == "geometry"


def test_run_complet(tmp_path, annotations):
    detections = [vehicle("1"), vehicle("2", parked=True)]
    zone = make_zone(tmp_path, {"1": True, "2": True, "3": False, "4": True}, detections,
                     {"1": {"pietons": 1}, "2": {}, "4": {"pietons": 5}})
    out = tmp_path / "evaluation"
    results = evaluate.run([zone, tmp_path / "zone_absente"], annotations, "test", out)
    assert set(results) == {"accord", "filtre", "comptes", "stationnes"}
    assert (out / "filtre_test.csv").exists() and (out / "resume_test.txt").exists()
    assert (out / "parts_annote_pipeline_test.png").exists()
    assert list(results["filtre"]["zone"]) == ["zone", evaluate.ALL_ZONES]
    assert "Filtre" in (out / "resume_test.txt").read_text(encoding="utf-8")


def test_partie_vide(tmp_path):
    path = write_csv(tmp_path / "a.csv", config.ANNOTATION_COLUMNS, [annotation("1", split="reglage")])
    with pytest.raises(RuntimeError, match="Aucune image"):
        evaluate.run([tmp_path], path, "test", tmp_path / "out")


def test_noms_affiches(tmp_path, annotations):
    zone = make_zone(tmp_path, {"1": True, "2": True}, [], {"1": {"pietons": 1}, "2": {}})
    results = evaluate.run([zone], annotations, "test", tmp_path / "out", names=["Ma zone"])
    assert list(results["filtre"]["zone"]) == ["Ma zone", evaluate.ALL_ZONES]
    with pytest.raises(RuntimeError, match="autant de noms"):
        evaluate.run([zone], annotations, "test", tmp_path / "out", names=["a", "b"])
