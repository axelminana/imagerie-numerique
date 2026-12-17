# Déclaration d'utilisation de l'IA générative

**Groupe 2** : Théo LASSALLE, Axel MINANA, Thomas BASTIEN, Louis CHAPON, Ilan MOCELLIN.

Cette déclaration suit la section 5 des modalités d'évaluation. Les passages
marqués **[À COMPLÉTER]** doivent être rédigés par les membres du groupe
eux-mêmes avant le dépôt.

## 1. Outils utilisés

| Outil | Version | Utilisé par |
|---|---|---|
| Claude (Anthropic), sur claude.ai, avec accès au dépôt GitHub et à un terminal | Claude Opus 5.5 pour les sessions de décembre 2026 ; **[À COMPLÉTER : modèle des sessions de novembre, visible dans l'historique claude.ai]** | Axel |
| **[À COMPLÉTER : autres outils (ChatGPT, Copilot…) utilisés par Théo, Thomas, Louis ou Ilan, ou « aucun » pour chacun]** | | |

Les commits produits directement par l'IA portent l'auteur « Claude » dans
l'historique Git ; les autres ont été préparés par l'IA puis appliqués et
poussés par Axel.

## 2. Parties du projet concernées

| Partie | Usage de l'IA | Ce que le groupe a fait |
|---|---|---|
| Organisation | Rédaction du plan de travail (`docs/`), proposition de répartition des rôles | Choix des rôles et du planning |
| Code (tous les modules) | Écriture de la plus grande partie du code et des tests | Exécution sur les données réelles, signalement des erreurs, choix entre les options proposées |
| Débogage | Diagnostic des erreurs (serveur de tuiles Mapillary qui renvoyait une page HTML, liste d'images incomplète, identifiants abîmés par Excel, classe « train » de YOLO) | Exécution des commandes de diagnostic, observations sur les images |
| Réglages | Calcul et comparaison des variantes sur la partie « réglage » du jeu annoté, proposition des seuils | Validation des choix, hypothèses testées (véhicules lointains, camion non détecté) |
| Annotation à la main | Aucune annotation : l'IA a seulement préparé les feuilles, vérifié leur cohérence et les a regroupées | 220 images annotées à la main par Axel, Théo et Ilan |
| Figures | Code des graphiques (`analysis.py`, `evaluate.py`) | Lecture et interprétation |
| Rédaction | README, `docs/reglages.md`, `resultats/README.md`, structure de cette déclaration, fiche de révision, diapositives et textes de présentation de la revue du 26/11 | **[À COMPLÉTER : relecture, modifications]** |
| Choix des zones | Propositions (zone rurale, centre-ville français…) | Choix final des trois zones par le groupe (San Francisco proposé par Axel) |

## 3. Nature de l'usage et exemples de requêtes

L'IA a été utilisée comme assistant de programmation et d'analyse : elle
écrivait le code et les tests, proposait des réglages chiffrés, et le groupe
exécutait tout sur ses machines, rapportait les sorties et décidait.
Requêtes représentatives (orthographe corrigée) :

- « Génère un PDF qui reprend en détail toutes les étapes que nous allons mettre en place ; si tu as des questions sur n'importe quel point, pose-les. Le but est de le partager à nos collègues pour leur expliquer le travail à faire. »
- « Où mettre le token Mapillary ? »
- « Je vais t'envoyer les 3 CSV complétés, ça te va ? » (vérification et regroupement des feuilles d'annotation)
- « Tu peux annoter 35 images à la main toi-même ? » L'IA a déconseillé de s'en servir comme vérité terrain (comptes peu fiables sur les foules, évaluation d'une IA par une autre IA) ; le groupe a annoté lui-même.
- « À San Francisco, j'ai noté des véhicules garés que l'algorithme ne voit peut-être pas parce qu'ils sont trop flous ; qu'est-ce que tu en penses ? » Cette hypothèse a été testée et a conduit à découvrir qu'un camion était détecté comme « train ».
- « Range bien le dépôt, fais le README, ajoute les résultats et fais la déclaration d'usage de l'IA. »

## 4. Vérification, compréhension et adaptation

Vérifications en place :

- **Tests automatiques** : 110 tests (`python -m pytest`), relancés sur les PC de l'école avant la plupart des fusions dans `main`.
- **Exécution réelle** : chaque étape a été lancée par le groupe sur les vraies données Mapillary ; les sorties ont été relues et renvoyées à l'IA quand elles posaient question.
- **Vérité terrain humaine** : le jeu annoté à la main (220 images, dont 20 annotées par deux personnes pour mesurer l'accord) sert de référence. Les réglages proposés par l'IA ont été choisis sur la partie « réglage » uniquement, et la partie « test » n'a servi qu'une fois, à la fin, pour mesurer la qualité réelle.
- **Contrôles visuels** : images d'exemple avec les boîtes de YOLO inspectées par le groupe, qui a repéré des erreurs (véhicule masqué par une barrière, camion non détecté) et en a fait vérifier la cause.
- **Limites assumées** : les résultats défavorables (surestimation des voitures au carrefour des pistes, trams vus comme des bus) sont conservés et présentés, pas corrigés après coup sur la partie test.

Limite de ce processus : les pull requests ont été fusionnées par Axel, sans
relecture systématique du code par un autre membre.

**[À COMPLÉTER par le groupe]** : comment chaque membre s'est approprié le
code et les résultats (qui a relu quels modules, ce qui a été modifié ou
refusé, ce qui a été compris ou réexpliqué en groupe, préparation du QCM n°2).
Les membres du groupe restent responsables de tout le contenu rendu.

## Annexe : journal chronologique

| Date | Membre | Outil | Usage | Partie concernée |
|---|---|---|---|---|
| 05/11/2026 | Axel | Claude | Rédaction du plan de travail (PDF dans `docs/`) à partir du sujet | Organisation du projet |
| 05/11/2026 | Axel | Claude | Génération de la structure du dépôt : `config.py`, `main.py`, signatures et docstrings des modules, fonctions utilitaires (`bbox_from_radius`, `haversine_m`, `covered_fraction`, `parse_yes_no`), tests, README | Tous les modules |
| 05/11/2026 | Axel | Claude | Implémentation de la collecte Mapillary (`mapillary_client.py`) et de ses tests ; diagnostic du serveur de tuiles qui renvoyait une page HTML, passage à l'API Graph | Étape 1 : collecte |
| 05/11/2026 | Axel | Claude | Implémentation de la détection YOLO (`detection.py`), du rapport (`report.py`), des versions provisoires `--filter none` et `--parked none`, et de leurs tests | Étapes 3 et 4 |
| 12/11/2026 | Axel | Claude | Implémentation du filtre BLIP-2 et CLIP (`filtering.py`) et de ses tests ; correction des descriptions CLIP qui pénalisaient les routes vides | Étape 2 : filtrage |
| 25/11/2026 | Axel | Claude | Implémentation de l'analyse statistique et des graphiques (`analysis.py`) et de ses tests | Étape 5 : analyse |
| 25/11/2026 | Axel | Claude | Diapositives et textes de présentation des contributions individuelles pour la revue de projet du 26/11 | Revue de projet |
| 26/11/2026 | Axel | Claude | Script de préparation et de regroupement des annotations (`prepare_annotation.py`), consigne d'annotation et tests | Évaluation : jeu annoté |
| 17/12/2026 | Axel | Claude | Regroupement et vérification des trois feuilles d'annotation (identifiants abîmés par Excel, cases vides), implémentation de `evaluate.py` et de ses tests, reprise des identifiants dans `prepare_annotation.py` | Évaluation |
| 17/12/2026 | Axel | Claude | Réglage du modèle et du seuil YOLO sur la partie réglage, implémentation de `parked.py` (règles géométrique et CLIP) et de ses tests | Étape 3 : détection et stationnés |
| 17/12/2026 | Axel | Claude | Réglage du filtre CLIP (analyse des scores, description des espaces piétons, seuil), du seuil d'association des conducteurs de deux-roues, ajout sans écrasement des annotations (`--append`) | Étapes 2 et 3, annotation |
| 17/12/2026 | Axel | Claude | Vérification et ajout des annotations de San Francisco ; enregistrement du score CLIP, de la taille d'image et du nombre de conducteurs dans `detections.csv` | Annotation, étape 3 |
| 17/12/2026 | Axel | Claude | Comparaison des règles géométrique et CLIP pour les stationnés sur les trois zones, choix du seuil CLIP, commande `parked.py --threshold` ; diagnostic de la classe « train » | Étape 3 : stationnés |
| 17/12/2026 | Axel | Claude | Rangement du dépôt pour le rendu : README, `docs/`, `resultats/` et `exporter_resultats.py`, figures « annoté contre pipeline » et cercle de 200 m sur les cartes, `requirements.txt`, structure de cette déclaration, fiche de révision du QCM n°2 | Rendu |
