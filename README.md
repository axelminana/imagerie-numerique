# Estimation des modalités de mobilité à partir d'images

Projet de groupe, Polycompétence Imagerie Numérique (Université Clermont Auvergne, 2026-2027).

À partir d'une latitude et d'une longitude, l'application télécharge les images
Mapillary prises dans un rayon d'environ 200 m, écarte les images inutilisables
avec un modèle vision-langage, détecte les usagers de la route avec YOLO et
produit un fichier `report.csv` avec le nombre d'objets de chaque catégorie par
image. Une analyse statistique compare ensuite trois zones géographiques.

Le plan de travail complet est dans [`docs/`](docs/).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt    # installer torch selon la version CUDA du GPU
cp .env.example .env               # puis y mettre son propre token Mapillary
```

## Utilisation

```bash
# pipeline complet sur une zone
python main.py -lat 45.800413 -lon 3.108813 -o report.csv --zone carrefour_pistes

# essai rapide sur CPU avec le plus petit modèle YOLO
python main.py -lat 45.800413 -lon 3.108813 --zone carrefour_pistes --max-images 20 \
               --detector yolo11n.pt --device cpu

# relancer seulement certaines étapes
python main.py -lat 45.800413 -lon 3.108813 --zone carrefour_pistes --steps detect,report

# analyse comparée de plusieurs zones
python analysis.py --zones data/carrefour_pistes data/damsplatz --names "Carrefour des pistes" "Place du Dam" --out figures/

# évaluation sur le jeu annoté (résultats dans evaluation/)
python evaluate.py --zones data/carrefour_pistes data/damsplatz --split reglage
python evaluate.py --zones data/carrefour_pistes data/damsplatz --split test

# compter les images disponibles autour d'un point (choix des zones)
python mapillary_client.py -lat 45.800413 -lon 3.108813 --radius 200

# aide complète
python main.py -h
```

## Filtre (étape 2)

```bash
# filtre seul sur une zone déjà collectée
python filtering.py --zone data/carrefour_pistes --method clip
python filtering.py --zone data/carrefour_pistes --method blip2

# toutes les variantes (3 questions BLIP-2, question de rejet, score CLIP)
# dans filter_variants.csv, pour choisir la règle sur le jeu annoté
python filtering.py --zone data/carrefour_pistes --variants

# comparer les variantes sur la partie réglage : variantes_filtre_reglage.csv
python evaluate.py --zones data/carrefour_pistes data/damsplatz --split reglage
```

Les modèles sont téléchargés au premier lancement depuis Hugging Face :
environ 1,7 Go pour CLIP (`clip-vit-large-patch14`) et 15 Go pour BLIP-2
(`blip2-opt-2.7b`). Pour les mettre sur un disque local plutôt que dans le
profil réseau, définir la variable `HF_HOME` avant de lancer, par exemple
`$env:HF_HOME = "D:\hf_cache"` sous PowerShell. BLIP-2 demande un GPU d'au
moins 10 Go en float16 ; avec moins, mettre `BLIP2_LOAD_8BIT = True` dans
`config.py` et installer `bitsandbytes`.

## Annotation à la main

```bash
# répartir les images téléchargées entre les annotateurs (dossier annotation/)
python prepare_annotation.py --zones data/carrefour_pistes data/damsplatz --annotateurs A B C

# une fois les feuilles remplies : les regrouper dans annotations/annotations.csv
python prepare_annotation.py --merge
```

Les identifiants que Excel abîme (`6,13064E+15`) sont repris dans le nom
du fichier image lors du regroupement. Ne pas rouvrir `annotations.csv`
dans Excel pour l'enregistrer.

Les règles d'annotation sont dans `annotation/consigne.txt`.

## Réglages (17/12/2026)

Choisis sur la partie « reglage » du jeu annoté (73 images, 2 zones), en
comparant les comptes prédits et annotés image par image (erreur absolue
moyenne, MAE). La partie « test » n'a pas servi à choisir.

Détection : `yolo11x.pt` avec un seuil de confiance de 0,15. Avec l'ancien
réglage (`yolo11s.pt`, 0,4), YOLO ne trouvait qu'environ la moitié des objets
annotés. Abaisser le seuil est ce qui compte le plus ; `yolo11x` est un peu
meilleur que `yolo11s` à seuil égal, pour environ 3 minutes par zone de 75
images sur CPU.

| Modèle | Seuil | Piétons détectés / annotés | MAE piétons | Véhicules détectés / annotés | MAE véhicules |
|---|---|---|---|---|---|
| yolo11s | 0,40 | 420 / 822 | 5,95 | 239 / 446 | 3,20 |
| yolo11s | 0,15 | 699 / 822 | 4,07 | 401 / 446 | 1,67 |
| yolo11x | 0,15 | 744 / 822 | 3,85 | 424 / 446 | 1,63 |

Véhicules : en circulation et stationnés confondus.

Stationnés (`--parked geometry`, défaut) : un deux-roues sans conducteur est
garé ; une voiture ou un camion dont le centre est à plus d'une largeur de
boîte du centre de l'image est garé (`PARKED_LATERAL_RATIO = 1.0`) ; un bus
n'est jamais garé. Véhicules en circulation, partie réglage :

| Zone | Annotés | Sans tri (`none`) | Avec `geometry` |
|---|---|---|---|
| Carrefour des pistes | 70 | 251 | 73 |
| Place du Dam | 91 | 173 | 48 |

La règle suppose une photo prise depuis la chaussée, dans l'axe de la rue.
Elle marche bien au carrefour des pistes, mais place du Dam, où beaucoup
d'images sont prises à pied depuis la place, elle classe à tort environ la
moitié des véhicules en circulation comme garés. `--parked clip` est une
alternative à évaluer pour ce cas.

## Organisation

| Fichier | Étape | Rôle |
|---|---|---|
| `main.py` | toutes | Options de la ligne de commande et enchaînement des étapes | 
| `config.py` | toutes | Catégories, correspondance COCO, colonnes des CSV, valeurs par défaut |
| `mapillary_client.py` | 1. Collecte | Images dans le rayon, sous-échantillonnage, téléchargement |
| `filtering.py` | 2. Filtrage | BLIP-2 et CLIP |
| `detection.py` | 3. Détection | YOLO, regroupement des classes, dédoublonnage des conducteurs |
| `parked.py` | 3. Détection | Véhicules stationnés ou en circulation |
| `report.py` | 4. Rapport | `detections.csv` vers `report.csv` |
| `analysis.py` | 5. Analyse | Statistiques, bootstrap, graphiques |
| `evaluate.py` | Évaluation | Comparaison avec `annotations/annotations.csv` |

Fichiers produits pour chaque zone, dans `data/<zone>/` (non versionné) :
`images/`, `metadata.csv`, `filter.csv`, `detections.csv`, `report.csv`.
Les colonnes de chaque fichier sont définies dans `config.py` et dans la
section 5 du plan de travail.

## Règles du groupe

- Une branche par fonctionnalité, fusion dans `main` par pull request relue par un autre membre.
- Le token Mapillary reste dans `.env`, jamais dans le code.
- Code commenté en français, une docstring par fonction, annotations de type.
- Sources ajoutées dans `references.md` et usages d'IA générative dans `usage_ia.md`, au fur et à mesure.
- Tests : `python -m pytest`.

## État d'avancement

| Étape | État |
|---|---|
| 1. Collecte | Fonctionnelle (API Graph, liste figée par zone) |
| 2. Filtrage | BLIP-2 et CLIP codés, à régler sur le jeu annoté (`--filter none` reste le défaut) |
| 3. Détection | Fonctionnelle et réglée (yolo11x, seuil 0,15) |
| 3. Stationnés | `geometry` réglée et par défaut ; `clip` codée, à régler |
| 4. Rapport | Fonctionnel |
| 5. Analyse | Fonctionnelle : indicateurs, bootstrap par séquence, khi-deux, graphiques |
| Évaluation | Fonctionnelle : accord entre annotateurs, filtre et variantes, comptes, stationnés |
| Jeu annoté | 149 images (2 zones), dont 20 annotées deux fois |
