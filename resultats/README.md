# Résultats

Copiés depuis les dossiers de travail par `python exporter_resultats.py`,
après les commandes de la section « Reproduire les résultats » du README
principal. Réglages : ceux de `config.py` au 17/12/2026.

## Contenu

| Dossier | Contenu |
|---|---|
| `zones/<zone>/report.csv` | Rendu demandé par le sujet : une ligne par image, nombre d'usagers en circulation de chaque catégorie |
| `zones/<zone>/metadata.csv` | Images Mapillary du cercle de 200 m (liste figée) ; `selected` = les 75 images tirées |
| `zones/<zone>/filter.csv` | Décision du filtre CLIP pour chaque image |
| `zones/<zone>/filter_variants.csv` | Scores CLIP utilisés pour régler le filtre (2 premières zones) |
| `zones/<zone>/detections.csv` | Une ligne par objet détecté : classe, boîte, conducteur, stationné, score CLIP |
| `zones/<zone>/exemples_detection/` | Images avec les boîtes de YOLO |
| `figures/` | Analyse : `stats.csv`, `comparaison.txt`, parts modales, comparaison avec intervalles de confiance, cartes, années de prise de vue |
| `evaluation/` | Comparaison avec le jeu annoté, parties `reglage` et `test` : `resume_<partie>.txt`, mesures en CSV, figure annoté contre pipeline |

Zones : `carrefour_pistes` (carrefour des pistes, Clermont-Ferrand),
`damsplatz` (place du Dam, Amsterdam), `san_francisco` (hôtel de ville de San Francisco).

## Chiffres principaux

Parts modales estimées par le pipeline (usagers en circulation, toutes les images retenues) :

| Zone | Images | Piétons | Véhicules légers | Camions | Bus | Vélos | Deux-roues motorisés |
|---|---|---|---|---|---|---|---|
| Carrefour des pistes | 75 | 16 % | 75 % | 7 % | 2 % | 0 % | 0 % |
| Place du Dam | 71 | 90 % | 4 % | 1 % | 1 % | 4 % | 0 % |
| San Francisco | 71 | 35 % | 54 % | 6 % | 3 % | 1 % | 0 % |

Khi-deux d'indépendance entre zones et catégories : V de Cramér = 0,49
(p-valeur trop optimiste, les objets d'une même séquence n'étant pas indépendants).

Qualité mesurée sur la partie `test` du jeu annoté (105 images gardées, jamais
utilisées pour les réglages), parts modales annotées → prédites :

| Zone | Piétons | Véhicules légers |
|---|---|---|
| Carrefour des pistes | 33 % → 16 % | 52 % → 77 % |
| Place du Dam | 88 % → 89 % | 3 % → 4 % |
| San Francisco | 42 % → 39 % | 49 % → 50 % |
| Trois zones | 68 % → 66 % | 23 % → 26 % |

Au carrefour des pistes, le tri des stationnés par CLIP laisse passer des
voitures garées (139 prédites pour 222 annotées) : la part des véhicules
légers y est surestimée d'environ 25 points. Les intervalles de confiance de
`figures/stats.csv` ne tiennent compte que de l'échantillonnage des images,
pas de cette erreur du pipeline.
