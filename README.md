# Estimation des modalités de mobilité à partir d'images

Mini-projet de Polycompétence Imagerie Numérique (Polytech Clermont, 2026-2027).

**Groupe 2** : Théo LASSALLE, Axel MINANA, Thomas BASTIEN, Louis CHAPON, Ilan MOCELLIN.

À partir d'une latitude et d'une longitude, l'application :

1. télécharge les images Mapillary prises dans un rayon de 200 m (`mapillary_client.py`) ;
2. écarte les images inutilisables avec le modèle vision-langage CLIP (`filtering.py`) ;
3. détecte les usagers avec YOLO11 (`detection.py`) et écarte les véhicules garés (`parked.py`) ;
4. écrit `report.csv` : nom de l'image et nombre d'objets de chaque catégorie (`report.py`) ;
5. compare ensuite plusieurs zones : parts modales, intervalles de confiance, khi-deux, graphiques (`analysis.py`).

Catégories : piétons, deux-roues, deux-roues motorisés, véhicules légers, bus, camions.
Un jeu de 220 images annotées à la main (`annotations/annotations.csv`) sert à
régler le pipeline et à mesurer sa qualité (`evaluate.py`).

Zones étudiées : le carrefour des pistes (Clermont-Ferrand), la place du Dam
(Amsterdam) et l'hôtel de ville de San Francisco. Les résultats sont dans
[`resultats/`](resultats/), avec un résumé des chiffres principaux.

## Installation

Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
cp .env.example .env               # puis y mettre son propre token Mapillary
```

Le token se crée sur mapillary.com (Dashboard, Developers). Au premier
lancement, YOLO11x (110 Mo) et CLIP (1,7 Go) sont téléchargés automatiquement.
Sur un PC dont le profil est sur le réseau, placer le cache des modèles sur un
disque local : `$env:HF_HOME = "$env:LOCALAPPDATA\hf_cache"` (PowerShell).

## Utilisation

```bash
python main.py -lat 45.800413 -lon 3.108813 -o report.csv
python main.py -h
```

Options imposées : `-lat`, `-lon`, `-o` (fichier de résultats, `report.csv`
par défaut) et `-h`. Les fichiers d'une zone sont écrits dans `data/<zone>/`.
Sans GPU, ajouter `--device cpu` (compter environ 5 minutes pour 75 images).
Sous PowerShell, une longitude négative s'écrit entre guillemets :
`'-lon=-122.4193'`.

## Reproduire les résultats

```bash
# 1. les trois zones (75 images tirées dans chaque cercle de 200 m)
python main.py -lat 45.800413 -lon 3.108813 --zone carrefour_pistes --max-images 75
python main.py -lat 52.373095 -lon 4.892453 --zone damsplatz --max-images 75
python main.py -lat 37.7793 '-lon=-122.4193' --zone san_francisco --max-images 75

# 2. analyse comparée (dossier figures/)
python analysis.py --zones data/carrefour_pistes data/damsplatz data/san_francisco --names "Carrefour des pistes" "Place du Dam" "Hôtel de ville de San Francisco" --out figures/

# 3. évaluation sur le jeu annoté (dossier evaluation/)
python evaluate.py --zones data/carrefour_pistes data/damsplatz data/san_francisco --names "Carrefour des pistes" "Place du Dam" "San Francisco" --split test

# 4. copie des résultats dans resultats/
python exporter_resultats.py
```

La liste des images de chaque zone est figée dans `metadata.csv` au premier
lancement : relancer donne les mêmes images. Les fichiers `metadata.csv` utilisés
sont dans `resultats/zones/` ; les copier dans `data/<zone>/` pour retrouver
exactement les mêmes images.

## Organisation

| Fichier | Rôle |
|---|---|
| `main.py` | Ligne de commande et enchaînement des étapes |
| `config.py` | Catégories, correspondance avec les classes COCO, colonnes des CSV, réglages |
| `mapillary_client.py` | Étape 1 : images dans le rayon, sous-échantillonnage, téléchargement |
| `filtering.py` | Étape 2 : filtre CLIP (et BLIP-2, codé mais non évalué faute de GPU) |
| `detection.py` | Étape 3 : YOLO, regroupement des classes, conducteurs de deux-roues |
| `parked.py` | Étape 3 : véhicules garés ou en circulation (CLIP, ou règle géométrique) |
| `report.py` | Étape 4 : `report.csv` |
| `analysis.py` | Étape 5 : statistiques et graphiques |
| `prepare_annotation.py` | Répartition des images à annoter et regroupement des feuilles |
| `evaluate.py` | Comparaison avec le jeu annoté |
| `exporter_resultats.py` | Copie des résultats dans `resultats/` |
| `tests/` | Tests automatiques : `python -m pytest` |

Documentation complémentaire :

- [`docs/reglages.md`](docs/reglages.md) : choix des modèles et des seuils, et pourquoi ;
- [`docs/commandes.md`](docs/commandes.md) : filtre seul, annotation à la main ;
- [`docs/Plan de travail projet mobilité.pdf`](docs/) : plan de travail initial ;
- [`usage_ia.md`](usage_ia.md) : déclaration d'utilisation de l'IA générative ;
- [`references.md`](references.md) : sources.

## Données

Les images viennent de Mapillary et sont sous licence CC BY-SA 4.0 : chaque
image est identifiée par son `image_id` et visible à l'adresse
`https://www.mapillary.com/app/?pKey=<image_id>`. Les images elles-mêmes ne
sont pas versionnées, sauf les exemples annotés par YOLO de `resultats/`.
