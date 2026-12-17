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

# les trois zones étudiées (guillemets autour de -lon si la longitude est négative, sous PowerShell)
python main.py -lat 45.800413 -lon 3.108813 --zone carrefour_pistes --max-images 75
python main.py -lat 52.373095 -lon 4.892453 --zone damsplatz --max-images 75
python main.py -lat 37.7793 '-lon=-122.4193' --zone san_francisco --max-images 75

# analyse comparée des trois zones
python analysis.py --zones data/carrefour_pistes data/damsplatz data/san_francisco --names "Carrefour des pistes" "Place du Dam" "Hôtel de ville de San Francisco" --out figures/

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

# zone annotée après coup : ajouter ses feuilles sans écraser les autres
python prepare_annotation.py --zones data/san_francisco --annotateurs Axel Ilan --doubles 0 --out annotation_sf
python prepare_annotation.py --merge --out annotation_sf --append
```

`--merge` refuse d'écraser un `annotations.csv` qui contient déjà des
annotations : il faut choisir `--append` (ajout) ou `--replace` (écrasement).

Les identifiants que Excel abîme (`6,13064E+15`) sont repris dans le nom
du fichier image lors du regroupement. Ne pas rouvrir `annotations.csv`
dans Excel pour l'enregistrer.

Les règles d'annotation sont dans `annotation/consigne.txt`.

## Réglages (17/12/2026)

Choisis sur la partie « reglage » du jeu annoté, en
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

Filtre : CLIP, seuil 0,2 (`CLIP_KEEP_THRESHOLD`). Les descriptions positives
d'origine ne parlaient que de rues vues depuis la chaussée ; les images de la
place du Dam (place piétonne, pleine de monde, sans voiture) avaient alors des
scores bas, jusqu'à 0,14, alors qu'elles sont exploitables. Après l'ajout de
« a busy pedestrian square or street in a city », tous les seuils de 0,10 à
0,30 gardent les 69 bonnes images et rejettent 2 des 4 images inutilisables ;
le seuil est pris au milieu de cette plage. Les deux images inutilisables
restantes ont des scores de 0,75 et 0,93 : aucun seuil ne les écarte sans
perdre de bonnes images. Sur ces zones, presque toutes les images Mapillary
sont exploitables et le filtre joue un rôle secondaire.

Conducteurs de deux-roues : `RIDER_OVERLAP_THRESHOLD` passe de 0,3 à 0,2.
Place du Dam, beaucoup de cyclistes n'étaient pas rattachés à leur vélo, qui
était alors compté comme garé : 34 vélos en circulation au lieu de 24, pour
52 annotés, sans effet notable sur les piétons.

Stationnés (`--parked clip`, défaut) : un deux-roues sans conducteur est
garé ; un bus n'est jamais garé ; chaque voiture ou camion est recadré et
comparé par CLIP à des descriptions « garé » et « en circulation », et il est
garé si le score atteint 0,4 (`PARKED_CLIP_THRESHOLD`). Seuil choisi sur la
partie réglage des trois zones. La règle géométrique (`--parked geometry` :
garé si le centre de la boîte est à plus d'une largeur de boîte du centre de
l'image) reste disponible.

Véhicules en circulation (voitures, camions, bus, deux-roues), partie réglage :

| Zone | Annotés | Sans tri | `geometry` | `clip` (0,4) |
|---|---|---|---|---|
| Carrefour des pistes | 70 | 251 | 73 | 138 |
| Place du Dam | 91 | 174 | 58 | 80 |
| San Francisco | 328 | 475 | 63 | 229 |

Part des véhicules légers parmi les usagers en circulation, partie réglage :

| Zone | Annotée | `geometry` | `clip` (0,4) |
|---|---|---|---|
| Carrefour des pistes | 57 % | 56 % | 73 % |
| Place du Dam | 3 % | 2 % | 4 % |
| San Francisco | 61 % | 26 % | 57 % |

La règle géométrique suppose une rue étroite vue dans son axe : parfaite au
carrefour des pistes, elle classe comme garées la plupart des voitures qui
roulent sur les grandes avenues de San Francisco. CLIP est le seul réglage
correct dans les trois zones, au prix d'une surestimation des voitures en
circulation au carrefour des pistes (73 % au lieu de 57 %).

Un autre seuil CLIP s'applique sans relancer CLIP :

```bash
python parked.py --zones data/carrefour_pistes data/damsplatz data/san_francisco --threshold 0.4
python main.py -lat 45.800413 -lon 3.108813 --zone carrefour_pistes --steps report
```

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
| 2. Filtrage | CLIP réglé et par défaut (seuil 0,2) ; BLIP-2 codé, non évalué faute de GPU |
| 3. Détection | Fonctionnelle et réglée (yolo11x, seuil 0,15) |
| 3. Stationnés | `clip` réglée et par défaut (seuil 0,4) ; `geometry` disponible |
| 4. Rapport | Fonctionnel |
| 5. Analyse | Fonctionnelle : indicateurs, bootstrap par séquence, khi-deux, graphiques |
| Évaluation | Fonctionnelle : accord entre annotateurs, filtre et variantes, comptes, stationnés |
| Jeu annoté | 220 images (3 zones), dont 20 annotées deux fois |
| Zones | Carrefour des pistes (Clermont), place du Dam (Amsterdam), hôtel de ville de San Francisco |
