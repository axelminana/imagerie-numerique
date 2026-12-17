# Réglages du pipeline (17/12/2026)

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

## Classes de COCO hors de nos catégories

YOLO ne garde que les classes de `COCO_TO_CATEGORY`. Un essai sur toutes les
images des trois zones, avec la seule classe « train », donne 12 détections :
5 place du Dam, dont 4 sur des images où les annotateurs ont noté un tram, 4 au
carrefour des pistes sur des images avec des camions souvent déjà détectés, et
3 à San Francisco, dont un camion de livraison vu comme un train à 0,89.
Rattacher « train » aux camions ajouterait des trams, que la consigne
d'annotation exclut : la classe reste ignorée. Les trams du Dam sont aussi
parfois détectés comme des bus.

## Évaluation finale

Une fois ces réglages figés, la partie « test » du jeu annoté a servi une seule
fois à mesurer la qualité du pipeline : voir `resultats/README.md` et
`resultats/evaluation/resume_test.txt`.
