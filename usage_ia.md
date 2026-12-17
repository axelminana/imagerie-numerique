# Usage des outils d'IA générative

Le sujet impose de signaler systématiquement l'usage d'outils d'IA générative.
Chaque usage est consigné ici au moment où il a lieu.

| Date | Membre | Outil | Usage | Partie concernée |
|---|---|---|---|---|
| 05/11/2026 | Axel | Claude (Anthropic) | Rédaction du plan de travail (PDF dans `docs/`) à partir du sujet | Organisation du projet |
| 05/11/2026 | Axel | Claude (Anthropic) | Génération de la structure du dépôt : `config.py`, `main.py`, signatures et docstrings des modules, fonctions utilitaires (`bbox_from_radius`, `haversine_m`, `covered_fraction`, `parse_yes_no`), tests, README | Tous les modules |
| 05/11/2026 | Axel | Claude (Anthropic) | Implémentation de la collecte Mapillary (`mapillary_client.py`) et de ses tests (`tests/test_mapillary_client.py`) | Étape 1 : collecte |
| 05/11/2026 | Axel | Claude (Anthropic) | Implémentation de la détection YOLO (`detection.py`), du rapport (`report.py`), des versions provisoires `--filter none` et `--parked none`, et de leurs tests | Étapes 3 et 4 |
| 25/11/2026 | Axel | Claude (Anthropic) | Implémentation de l'analyse statistique et des graphiques (`analysis.py`) et de ses tests (`tests/test_analysis.py`) | Étape 5 : analyse |
| 25/11/2026 | Axel | Claude (Anthropic) | Préparation des diapositives de la revue de projet du 26/11 | Revue de projet |
| 26/11/2026 | Axel | Claude (Anthropic) | Script de préparation et de regroupement des annotations (`prepare_annotation.py`), consigne d'annotation et tests | Évaluation : jeu annoté |
| 17/12/2026 | Axel | Claude (Anthropic) | Regroupement et vérification des trois feuilles d'annotation (identifiants abîmés par Excel, cases vides), implémentation de `evaluate.py` et de ses tests, reprise des identifiants dans `prepare_annotation.py` | Évaluation |
| 17/12/2026 | Axel | Claude (Anthropic) | Réglage du modèle et du seuil YOLO sur la partie réglage, implémentation de `parked.py` (règles géométrique et CLIP) et de ses tests, réglage de la règle géométrique | Étape 3 : détection et stationnés |
| 17/12/2026 | Axel | Claude (Anthropic) | Réglage du filtre CLIP (analyse des scores, description des espaces piétons, seuil), du seuil d'association des conducteurs de deux-roues, ajout sans écrasement des annotations (`--append`), mise à jour du README | Étapes 2 et 3, annotation |
| 17/12/2026 | Axel | Claude (Anthropic) | Vérification et ajout des annotations de San Francisco ; enregistrement du score CLIP, de la taille d'image et du nombre de conducteurs dans `detections.csv` pour régler le tri des stationnés | Annotation, étape 3 |
| 17/12/2026 | Axel | Claude (Anthropic) | Comparaison des règles géométrique et CLIP pour les stationnés sur les trois zones, choix du seuil CLIP, commande `parked.py --threshold` | Étape 3 : stationnés |
