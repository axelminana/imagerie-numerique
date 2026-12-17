"""Tests du tri des véhicules stationnés (parked.py), sans modèle.

Lancer : python -m pytest tests/test_parked.py -v
"""
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import detection  # noqa: E402
import parked  # noqa: E402

WIDTH, HEIGHT = 2000, 1500


def det(category, x1, x2, y1=800, y2=1000, image_id="1", **extra):
    return {"image_id": image_id, "category": category, "x1": x1, "x2": x2,
            "y1": y1, "y2": y2, "conf": 0.9, "image_width": WIDTH,
            "image_height": HEIGHT, **extra}


# ---------------------------------------------------------------------------
# Règle géométrique
# ---------------------------------------------------------------------------
def test_decalage_en_largeurs_de_boite():
    # centre à 1300 px, soit 300 px du centre de l'image, boîte de 200 px : 1,5 largeur
    assert parked.lateral_ratio(det("vehicules_legers", 1200, 1400), WIDTH) == 1.5
    assert parked.lateral_ratio(det("vehicules_legers", 900, 1100), WIDTH) == 0


def test_voiture_devant_en_circulation_voiture_sur_le_cote_garee():
    devant = det("vehicules_legers", 900, 1100)
    cote = det("vehicules_legers", 1500, 1700)               # 3 largeurs à droite
    assert not parked.parked_by_geometry(devant, WIDTH, HEIGHT)
    assert parked.parked_by_geometry(cote, WIDTH, HEIGHT)


def test_regle_independante_de_la_distance():
    # même véhicule deux fois plus loin : deux fois plus petit et deux fois plus près du centre
    proche = det("vehicules_legers", 1400, 1800)
    loin = det("vehicules_legers", 1200, 1400)
    assert parked.lateral_ratio(proche, WIDTH) == parked.lateral_ratio(loin, WIDTH)


def test_bus_jamais_gare():
    assert not parked.parked_by_geometry(det("bus", 1700, 1900), WIDTH, HEIGHT)


def test_largeur_inconnue_pas_garee():
    assert not parked.parked_by_geometry(det("vehicules_legers", 1700, 1900), 0, 0)


def test_deux_roues_sans_conducteur_gare():
    seul = det("deux_roues", 900, 1000, n_riders=0)
    monte = det("deux_roues", 900, 1000, n_riders=1)
    assert parked.parked_by_geometry(seul, WIDTH, HEIGHT)
    assert not parked.parked_by_geometry(monte, WIDTH, HEIGHT)


def test_mark_riders_compte_les_conducteurs():
    dets = [det("deux_roues", 100, 200, 150, 250), det("pietons", 120, 180, 80, 220),
            det("deux_roues_motorises", 600, 800, 150, 250),
            det("deux_roues", 1000, 1100, 150, 250)]               # vélo seul
    detection.mark_riders(dets)
    assert [d.get("n_riders") for d in dets] == [1, None, 0, 0]


# ---------------------------------------------------------------------------
# Étape complète
# ---------------------------------------------------------------------------
def test_mark_parked_geometry():
    dets = [det("vehicules_legers", 900, 1100), det("vehicules_legers", 1500, 1700),
            det("deux_roues", 100, 200, n_riders=0), det("pietons", 300, 350)]
    parked.mark_parked(dets, Path("."), strategy="geometry")
    assert [d["parked"] for d in dets] == [False, True, True, ""]
    assert [d["parked_method"] for d in dets] == ["geometry"] * 3 + [""]


def test_mark_parked_none():
    dets = [det("vehicules_legers", 1500, 1700), det("deux_roues", 100, 200, n_riders=0)]
    parked.mark_parked(dets, Path("."), strategy="none")
    assert [d["parked"] for d in dets] == [False, False]


def test_strategie_inconnue():
    with pytest.raises(ValueError, match="inconnue"):
        parked.mark_parked([], Path("."), strategy="magie")


def test_recadrage_avec_marge():
    image = Image.new("RGB", (WIDTH, HEIGHT))
    crop = parked.crop_box(image, det("vehicules_legers", 100, 300, 500, 600), margin=0.5)
    assert crop.size == (400, 200)
    bord = parked.crop_box(image, det("vehicules_legers", 0, 200, 0, 100), margin=0.5)
    assert bord.size == (300, 150)                     # coupé au bord de l'image


def test_mark_parked_clip(monkeypatch, tmp_path):
    """CLIP ne tranche que pour les voitures et camions ; les deux-roues gardent leur règle."""
    (tmp_path / "images").mkdir()
    Image.new("RGB", (WIDTH, HEIGHT)).save(tmp_path / "images" / "1.jpg")
    (tmp_path / config.METADATA_FILE).write_text("image_id,path\n1,images/1.jpg\n", encoding="utf-8")

    import filtering
    import utils
    monkeypatch.setattr(filtering, "load_clip", lambda device: (None, None))
    monkeypatch.setattr(utils, "resolve_device", lambda device: "cpu")
    # premier recadrage : « garé » ; second : « en circulation »
    answers = iter([[0.8, 0.0, 0.0, 0.2, 0.0, 0.0], [0.1, 0.0, 0.0, 0.9, 0.0, 0.0]])
    monkeypatch.setattr(filtering, "clip_probabilities",
                        lambda crops, texts, p, m, d: [next(answers) for _ in crops])

    dets = [det("vehicules_legers", 900, 1100), det("camions", 1500, 1700),
            det("deux_roues", 100, 200, n_riders=0)]
    parked.mark_parked(dets, tmp_path, strategy="clip", device="cpu")
    assert [d["parked"] for d in dets] == [True, False, True]
    assert {d["parked_method"] for d in dets} == {"clip"}
    assert [d.get("parked_score") for d in dets] == [0.8, 0.1, None]    # gardé pour le réglage


def test_nouveau_seuil_sans_relancer_clip(tmp_path):
    rows = [
        {"image_id": "1", "category": "vehicules_legers", "parked": True,
         "parked_method": "clip", "parked_score": 0.45},
        {"image_id": "1", "category": "camions", "parked": False,
         "parked_method": "clip", "parked_score": 0.30},
        {"image_id": "1", "category": "deux_roues", "parked": True,
         "parked_method": "clip", "parked_score": ""},          # règle du conducteur
        {"image_id": "1", "category": "pietons", "parked": "", "parked_method": ""},
    ]
    detection.write_detections(rows, tmp_path / config.DETECTIONS_FILE)
    assert parked.rethreshold(tmp_path, 0.5) == 1               # seul le deux-roues reste garé
    with open(tmp_path / config.DETECTIONS_FILE, encoding="utf-8") as handle:
        import csv
        result = [r["parked"] for r in csv.DictReader(handle)]
    assert result == ["False", "False", "True", ""]
    assert parked.rethreshold(tmp_path, 0.25) == 3


def test_nouveau_seuil_sans_score(tmp_path):
    detection.write_detections([{"image_id": "1", "category": "vehicules_legers",
                                 "parked": False, "parked_method": "geometry"}],
                               tmp_path / config.DETECTIONS_FILE)
    with pytest.raises(RuntimeError, match="aucun score"):
        parked.rethreshold(tmp_path)
