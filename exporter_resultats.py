"""Copie les résultats du projet dans resultats/, pour le dépôt Git et Moodle.

Les dossiers de travail data/, figures/ et evaluation/ ne sont pas versionnés
(images Mapillary, fichiers volumineux). Ce script en extrait les résultats à
rendre et les range dans resultats/ :

    resultats/
        zones/<zone>/      report.csv (rendu demandé par le sujet), metadata.csv
                           (liste figée des images), filter.csv, filter_variants.csv,
                           detections.csv, exemples_detection/ (images avec les boîtes)
        figures/           sorties de analysis.py (stats.csv, comparaison.txt, graphiques)
        evaluation/        sorties de evaluate.py (parties reglage et test)

Les sous-dossiers zones/, figures/ et evaluation/ de resultats/ sont vidés puis
recopiés ; resultats/README.md n'est pas touché.

Exemple :
    python exporter_resultats.py
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import config

log = logging.getLogger(__name__)

DEFAULT_ZONES = [config.DATA_DIR / z for z in ("carrefour_pistes", "damsplatz", "san_francisco")]
ZONE_FILES = [config.REPORT_FILE, config.METADATA_FILE, config.FILTER_FILE,
              config.FILTER_VARIANTS_FILE, config.DETECTIONS_FILE]


def _replace_dir(path: Path) -> Path:
    """Vide (ou crée) un dossier de resultats/."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def export(zone_dirs: list[Path], figures_dir: Path, evaluation_dir: Path,
           out_dir: Path = Path("resultats")) -> list[Path]:
    """Copie les résultats dans out_dir et retourne la liste des fichiers copiés."""
    out_dir = Path(out_dir)
    copied: list[Path] = []

    zones_out = _replace_dir(out_dir / "zones")
    for zone_dir in map(Path, zone_dirs):
        if not (zone_dir / config.REPORT_FILE).exists():
            raise RuntimeError(f"{zone_dir / config.REPORT_FILE} introuvable : lancez d'abord main.py.")
        target = zones_out / zone_dir.name
        target.mkdir()
        for name in ZONE_FILES:
            if (zone_dir / name).exists():
                copied.append(Path(shutil.copy2(zone_dir / name, target / name)))
            else:
                log.warning("%s : %s absent, ignoré", zone_dir.name, name)
        examples = zone_dir / config.EXAMPLES_DIR
        if examples.is_dir():
            (target / config.EXAMPLES_DIR).mkdir()
            for image in sorted(examples.glob("*.jpg")):
                copied.append(Path(shutil.copy2(image, target / config.EXAMPLES_DIR / image.name)))

    for source, name in ((figures_dir, "figures"), (evaluation_dir, "evaluation")):
        source = Path(source)
        if not source.is_dir():
            log.warning("%s absent : lancez %s", source,
                        "analysis.py" if name == "figures" else "evaluate.py")
            continue
        target = _replace_dir(out_dir / name)
        for path in sorted(p for p in source.iterdir() if p.is_file()):
            copied.append(Path(shutil.copy2(path, target / path.name)))

    log.info("%d fichier(s) copié(s) dans %s", len(copied), out_dir)
    return copied


def main(argv: list[str] | None = None) -> int:
    """Copie les résultats des zones, de l'analyse et de l'évaluation dans resultats/."""
    parser = argparse.ArgumentParser(description="Copie des résultats dans resultats/.")
    parser.add_argument("--zones", nargs="+", type=Path, default=DEFAULT_ZONES)
    parser.add_argument("--figures", type=Path, default=Path(config.FIGURES_DIR))
    parser.add_argument("--evaluation", type=Path, default=Path("evaluation"))
    parser.add_argument("--out", type=Path, default=Path("resultats"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    try:
        export(args.zones, args.figures, args.evaluation, args.out)
    except RuntimeError as error:
        log.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
