"""Étape 3 (suite) : véhicules stationnés ou en circulation (responsable : R4).

Remplit les colonnes parked et parked_method des détections de véhicules
(section 6.4 du plan). Les piétons ne sont pas concernés.

Stratégies (config.PARKED_STRATEGIES) :
    - "none"     : aucun véhicule n'est marqué stationné (référence)
    - "geometry" : règle sur la position de la boîte dans l'image
    - "clip"     : question à CLIP sur le recadrage de chaque voiture ou camion
                   (stratégie par défaut)

Dans les deux dernières stratégies, les deux-roues suivent la même règle : un
vélo ou une moto sans conducteur (n_riders nul, calculé par mark_riders) est
stationné. Les bus ne sont jamais marqués stationnés. Seuls les voitures et
camions (config.PARKED_FOUR_WHEELERS) dépendent de la stratégie choisie.

Règle géométrique des voitures et camions : la plupart des images Mapillary
sont prises depuis la chaussée, caméra dans l'axe de la rue. Un véhicule dont
le centre est décalé horizontalement de plus de config.PARKED_LATERAL_RATIO
fois sa propre largeur par rapport au centre de l'image est considéré comme
garé sur le côté. Diviser par la largeur de la boîte rend la règle à peu près
indépendante de la distance : plus un véhicule est loin, plus il est petit et
plus il est proche du centre, dans les mêmes proportions.
Cette règle marche dans les rues étroites (carrefour des pistes) mais pas sur
les grandes avenues à plusieurs voies (San Francisco), où les voitures qui
roulent sur les voies latérales passent pour garées.

Stratégie CLIP : chaque voiture ou camion est recadré avec une marge et
comparé à des descriptions « garé » et « en circulation » (config) ; il est
garé si la probabilité des descriptions « garé » atteint
config.PARKED_CLIP_THRESHOLD. Le score est gardé dans detections.csv
(parked_score) : un autre seuil s'applique sans relancer CLIP avec
    python parked.py --zones data/carrefour_pistes --threshold 0.35
puis l'étape report. Seuils choisis sur la partie « reglage » du jeu annoté
(voir README, section Réglages).
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import config

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Règles
# ---------------------------------------------------------------------------
def lateral_ratio(detection: dict, image_width: int) -> float:
    """Décalage horizontal du centre de la boîte par rapport au centre de l'image,
    exprimé en largeurs de boîte."""
    width = detection["x2"] - detection["x1"]
    if width <= 0:
        return 0.0
    center = (detection["x1"] + detection["x2"]) / 2
    return abs(center - image_width / 2) / width


def two_wheeler_parked(detection: dict) -> bool:
    """Un deux-roues sans conducteur est stationné (consigne d'annotation)."""
    return detection.get("n_riders", 0) == 0


def parked_by_geometry(detection: dict, image_width: int, image_height: int,
                       ratio: float = config.PARKED_LATERAL_RATIO) -> bool:
    """Stratégie "geometry" pour un véhicule (voir la docstring du module).

    image_height n'est pas utilisée par la règle retenue ; elle reste dans la
    signature pour tester d'autres règles (position verticale, taille).
    """
    category = detection["category"]
    if category in config.TWO_WHEELER_CATEGORIES:
        return two_wheeler_parked(detection)
    if category in config.PARKED_FOUR_WHEELERS and image_width > 0:
        return lateral_ratio(detection, image_width) > ratio
    return False


def crop_box(image, detection: dict, margin: float = 0.2):
    """Recadrage de la boîte agrandie de margin fois sa taille de chaque côté."""
    width, height = image.size
    w, h = detection["x2"] - detection["x1"], detection["y2"] - detection["y1"]
    box = (max(0, int(detection["x1"] - margin * w)), max(0, int(detection["y1"] - margin * h)),
           min(width, int(detection["x2"] + margin * w)), min(height, int(detection["y2"] + margin * h)))
    return image.crop(box)


def parked_by_clip(image_path: Path, detection: dict, processor, model,
                   margin: float = 0.2, device: str = "cuda") -> bool:
    """Découpe la boîte avec une marge et compare les descriptions « garé » et
    « en circulation » de config avec CLIP. Pour un seul véhicule : mark_parked
    regroupe les recadrages par lots, ce qui est bien plus rapide.
    """
    from utils import load_rgb

    crop = crop_box(load_rgb(image_path), detection, margin)
    return _clip_decisions([crop], processor, model, device)[0]


def _clip_scores(crops: list, processor, model, device: str) -> list[float]:
    """Score CLIP de chaque recadrage : probabilité totale des descriptions « garé »."""
    from filtering import clip_probabilities

    texts = config.PARKED_CLIP_PROMPTS + config.MOVING_CLIP_PROMPTS
    n_parked = len(config.PARKED_CLIP_PROMPTS)
    return [round(sum(probs[:n_parked]), 4)
            for probs in clip_probabilities(crops, texts, processor, model, device)]


def _clip_decisions(crops: list, processor, model, device: str) -> list[bool]:
    """Décision CLIP : garé si le score atteint config.PARKED_CLIP_THRESHOLD."""
    return [score >= config.PARKED_CLIP_THRESHOLD
            for score in _clip_scores(crops, processor, model, device)]


def _image_paths(zone_dir: Path) -> dict[str, Path]:
    """image_id -> chemin de l'image, d'après metadata.csv."""
    paths = {}
    with open(zone_dir / config.METADATA_FILE, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("path"):
                paths[row["image_id"]] = zone_dir / row["path"]
    return paths


def _mark_by_clip(vehicles: list[dict], zone_dir: Path, device: str) -> None:
    """Applique CLIP aux voitures et camions, par lots de recadrages."""
    from tqdm import tqdm

    from filtering import load_clip
    from utils import batched, free_gpu_memory, load_rgb, resolve_device

    targets = [d for d in vehicles if d["category"] in config.PARKED_FOUR_WHEELERS]
    if not targets:
        return
    device = resolve_device(device)
    processor, model = load_clip(device)
    paths = _image_paths(zone_dir)
    images: dict[str, object] = {}
    for batch in tqdm(batched(targets, config.VLM_BATCH_SIZE), desc="CLIP stationnés", unit="lot"):
        crops = []
        for det in batch:
            if det["image_id"] not in images:
                images.clear()          # une seule image en mémoire à la fois (détections triées)
                images[det["image_id"]] = load_rgb(paths[det["image_id"]])
            crops.append(crop_box(images[det["image_id"]], det, config.PARKED_CLIP_MARGIN))
        for det, score in zip(batch, _clip_scores(crops, processor, model, device)):
            det["parked_score"] = score       # gardé dans detections.csv pour régler le seuil
            det["parked"] = score >= config.PARKED_CLIP_THRESHOLD
    del model
    free_gpu_memory()


# ---------------------------------------------------------------------------
# Étape
# ---------------------------------------------------------------------------
def mark_parked(detections: list[dict], zone_dir: Path,
                strategy: str = config.DEFAULT_PARKED_STRATEGY,
                device: str = "cuda") -> list[dict]:
    """Remplit parked et parked_method pour les détections de config.VEHICLE_CATEGORIES.

    Les piétons gardent des valeurs vides. La stratégie "none" ne marque aucun
    véhicule comme stationné. Les détections doivent contenir image_width
    (fourni par run_yolo) et, pour les deux-roues, n_riders (fourni par mark_riders).
    Retourne la liste de détections complétée.
    """
    if strategy not in config.PARKED_STRATEGIES:
        raise ValueError(f"stratégie inconnue : {strategy!r} (choix : {config.PARKED_STRATEGIES})")

    vehicles = []
    for det in detections:
        if det["category"] in config.VEHICLE_CATEGORIES:
            det["parked_method"] = strategy
            if strategy == "none":
                det["parked"] = False
            else:
                det["parked"] = parked_by_geometry(det, det.get("image_width", 0),
                                                   det.get("image_height", 0))
            vehicles.append(det)
        else:
            det["parked"], det["parked_method"] = "", ""

    if strategy == "clip":
        # deux-roues et bus gardent la règle géométrique ; CLIP tranche pour les autres
        _mark_by_clip(sorted(vehicles, key=lambda d: d["image_id"]), Path(zone_dir), device)

    n_parked = sum(bool(d["parked"]) for d in vehicles)
    log.info("Stationnés (%s) : %d véhicule(s) sur %d", strategy, n_parked, len(vehicles))
    return detections


# ---------------------------------------------------------------------------
# Nouveau seuil sans relancer CLIP
# ---------------------------------------------------------------------------
def rethreshold(zone_dir: Path, threshold: float = config.PARKED_CLIP_THRESHOLD) -> int:
    """Réapplique un seuil CLIP aux détections déjà calculées avec --parked clip.

    Seules les voitures et camions qui ont un parked_score sont modifiés ; les
    deux-roues et les bus gardent leur décision. Réécrit detections.csv et
    retourne le nombre de véhicules garés. Il faut ensuite relancer l'étape report.
    """
    path = Path(zone_dir) / config.DETECTIONS_FILE
    if not path.exists():
        raise RuntimeError(f"{path} introuvable : lancez d'abord l'étape detect.")
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    scored = [r for r in rows if r.get("parked_score", "").strip()]
    if not scored:
        raise RuntimeError(f"{path} ne contient aucun score CLIP : relancez detect avec --parked clip.")
    for row in scored:
        row["parked"] = float(row["parked_score"]) >= threshold
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=config.DETECTION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    n_parked = sum(str(r["parked"]) == "True" for r in rows)
    log.info("%s : seuil %.2f, %d véhicule(s) garé(s)", Path(zone_dir).name, threshold, n_parked)
    return n_parked


def main(argv: list[str] | None = None) -> int:
    """Réapplique le seuil CLIP des stationnés à une ou plusieurs zones."""
    parser = argparse.ArgumentParser(description="Nouveau seuil CLIP pour les stationnés, sans relancer CLIP.")
    parser.add_argument("--zones", nargs="+", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=config.PARKED_CLIP_THRESHOLD,
                        help="seuil (défaut : %(default)s, valeur de config.py)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    try:
        for zone in args.zones:
            rethreshold(zone, args.threshold)
    except RuntimeError as error:
        log.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
