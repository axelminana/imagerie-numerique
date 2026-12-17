# Commandes détaillées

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
