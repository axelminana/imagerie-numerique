"""Paramètres communs à tous les modules du projet.

Ce fichier centralise les catégories, la correspondance avec les classes COCO,
les noms et colonnes des fichiers intermédiaires (section 5 du plan de travail)
et les valeurs par défaut. Toute modification des contrats de données se fait
ici et doit être annoncée à tout le groupe.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Catégories du projet (ordre des colonnes de report.csv)
# ---------------------------------------------------------------------------
CATEGORIES: list[str] = [
    "pietons",
    "deux_roues",
    "deux_roues_motorises",
    "vehicules_legers",
    "bus",
    "camions",
]

# Correspondance classe COCO renvoyée par YOLO -> catégorie du projet.
# Les classes absentes de ce dictionnaire sont ignorées.
COCO_TO_CATEGORY: dict[str, str] = {
    "person": "pietons",
    "bicycle": "deux_roues",
    "motorcycle": "deux_roues_motorises",
    "car": "vehicules_legers",
    "bus": "bus",
    "truck": "camions",
}

# Catégories concernées par le tri stationné / en circulation (section 6.4).
VEHICLE_CATEGORIES: list[str] = [c for c in CATEGORIES if c != "pietons"]

# Catégories sur lesquelles une personne peut être conductrice (section 6.3).
TWO_WHEELER_CATEGORIES: tuple[str, ...] = ("deux_roues", "deux_roues_motorises")

# ---------------------------------------------------------------------------
# Dossiers et fichiers
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
IMAGES_DIR = "images"
FIGURES_DIR = "figures"

METADATA_FILE = "metadata.csv"
FILTER_FILE = "filter.csv"
FILTER_VARIANTS_FILE = "filter_variants.csv"
DETECTIONS_FILE = "detections.csv"
REPORT_FILE = "report.csv"
STATS_FILE = "stats.csv"

# ---------------------------------------------------------------------------
# Contrats de données : colonnes de chaque fichier CSV (section 5 du plan)
# ---------------------------------------------------------------------------
METADATA_COLUMNS: list[str] = [
    "image_id", "sequence_id", "lat", "lon", "distance_m",
    "captured_at", "compass_angle", "is_pano", "selected", "path",
]
FILTER_COLUMNS: list[str] = ["image_id", "method", "answer", "score", "keep"]
DETECTION_COLUMNS: list[str] = [
    "image_id", "coco_class", "category", "conf",
    "x1", "y1", "x2", "y2", "image_width", "image_height",
    "is_rider", "n_riders", "parked", "parked_method", "parked_score",
]
REPORT_COLUMNS: list[str] = ["image"] + CATEGORIES
STATS_COLUMNS: list[str] = [
    "zone", "category", "count", "share", "share_low", "share_high",
    "presence_rate", "mean_per_image",
]
ANNOTATION_COLUMNS: list[str] = (
    ["image_id", "split", "keep"] + CATEGORIES + ["stationnes", "annotateur", "commentaire"]
)

# ---------------------------------------------------------------------------
# Étape 1 : collecte Mapillary
# ---------------------------------------------------------------------------
MAPILLARY_TOKEN_ENV = "MAPILLARY_TOKEN"     # nom de la variable d'environnement
MAPILLARY_TILE_URL = (
    "https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}?access_token={token}"
)
MAPILLARY_GRAPH_URL = "https://graph.mapillary.com/{image_id}"
MAPILLARY_IMAGE_FIELDS = "thumb_2048_url,captured_at,compass_angle,is_pano"
MAPILLARY_GRAPH_IMAGES_URL = "https://graph.mapillary.com/images"
MAPILLARY_LIST_FIELDS = "id,geometry,sequence,captured_at,compass_angle,is_pano,thumb_2048_url"
MAPILLARY_GRAPH_LIMIT = 2000                # maximum d'images par requête /images
MAPILLARY_MAX_SPLIT_DEPTH = 4               # découpages successifs de la boîte au maximum
MAPILLARY_CELL_M = 50                       # côté des cases interrogées séparément
MAPILLARY_MAX_PASSES = 5                    # passes au maximum sur toutes les cases
MAPILLARY_STABLE_RATIO = 0.01               # arrêt si une passe ajoute moins de 1 % d'images
MAPILLARY_SOURCE = "graph"                  # "graph" ou "tiles" (méthode de test_student.py)
USER_AGENT = "projet-imagerie-numerique/1.0 (Polytech Clermont)"
MAPILLARY_TILE_ZOOM = 14                    # seul niveau de zoom servi par l'API
MAPILLARY_TILE_LAYER = "image"

DEFAULT_RADIUS_M = 200
DEFAULT_SPACING_M = 15                      # à valider le 12/11
REQUEST_TIMEOUT_S = 20
REQUEST_RETRIES = 3

# ---------------------------------------------------------------------------
# Étape 2 : filtrage vision-langage (valeurs à régler sur la partie réglage)
# ---------------------------------------------------------------------------
BLIP2_MODEL = "Salesforce/blip2-opt-2.7b"
BLIP2_PROMPTS: list[str] = [
    "Question: Is this a street scene viewed from a road? Answer yes or no. Answer:",
    "Question: Does this image show a road open to traffic? Answer yes or no. Answer:",
    "Question: Was this photo taken from a street or a sidewalk? Answer yes or no. Answer:",
]
BLIP2_REJECT_PROMPT = "Question: Is this a parking lot? Answer yes or no. Answer:"
BLIP2_PROMPT_INDEX = 0                      # question utilisée par filter.csv (à choisir)
BLIP2_USE_REJECT = False                    # ajouter la question de rejet (variante à tester)
BLIP2_LOAD_8BIT = False                     # True si le GPU a moins de 10 Go (bitsandbytes)
BLIP2_MAX_NEW_TOKENS = 5                    # réponse courte : "yes" ou "no"

CLIP_MODEL = "openai/clip-vit-large-patch14"
# Les descriptions positives décrivent le point de vue, pas la présence de trafic :
# une route vide doit être gardée (elle compte avec des zéros dans le rapport).
CLIP_POSITIVE_PROMPTS: list[str] = [
    "a photo of a street taken from the road",
    "a city street seen from the sidewalk",
    "a road seen from a car dashboard camera",
    "an empty road with no cars",
    "a busy pedestrian square or street in a city",
]
CLIP_NEGATIVE_PROMPTS: list[str] = [
    "a parking lot full of parked cars",
    "the inside of a car",
    "a building facade",
    "a blurry photo",
]
CLIP_KEEP_THRESHOLD = 0.2                   # réglé le 17/12 : milieu de la plage 0,10-0,30 où toutes les bonnes images sont gardées
VLM_BATCH_SIZE = 8                          # images par lot pour BLIP-2 et CLIP
DEFAULT_FILTER = "clip"                     # réglé le 17/12 sur la partie réglage

# ---------------------------------------------------------------------------
# Étape 3 : détection YOLO
# ---------------------------------------------------------------------------
DEFAULT_DETECTOR = "yolo11x.pt"            # réglé le 17/12 : un peu meilleur que yolo11s
DEFAULT_CONF = 0.15                         # réglé le 17/12 sur la partie réglage (0,4 ratait la moitié des objets)
DEFAULT_IMGSZ = 1280
RIDER_OVERLAP_THRESHOLD = 0.2               # part de la boîte de la personne couverte (réglé le 17/12, 0,3 auparavant)
RIDER_CAPACITY: dict[str, int] = {"deux_roues": 1, "deux_roues_motorises": 2}  # conducteurs max
YOLO_BATCH_SIZE = 8                         # images par appel à YOLO
N_DETECTION_EXAMPLES = 10                   # images annotées sauvegardées pour la soutenance
EXAMPLES_DIR = "exemples_detection"
PARKED_STRATEGIES: tuple[str, ...] = ("none", "geometry", "clip")
DEFAULT_PARKED_STRATEGY = "clip"            # réglé le 17/12 sur la partie réglage des 3 zones
PARKED_FOUR_WHEELERS: tuple[str, ...] = ("vehicules_legers", "camions")  # les bus ne sont jamais garés
PARKED_LATERAL_RATIO = 1.0                  # décalage au centre, en largeurs de boîte (réglé le 17/12)
PARKED_CLIP_PROMPTS: list[str] = [
    "a car parked on the side of the street",
    "a row of parked cars along the sidewalk",
    "a car parked in a parking space",
]
MOVING_CLIP_PROMPTS: list[str] = [
    "a car driving on the road",
    "the back of a car driving ahead in traffic",
    "a car waiting at a traffic light",
]
PARKED_CLIP_THRESHOLD = 0.4                 # réglé le 17/12 sur la partie réglage des 3 zones
PARKED_CLIP_MARGIN = 0.2                    # marge autour de la boîte, en fraction de sa taille

# ---------------------------------------------------------------------------
# Étape 5 : analyse
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_BOOTSTRAP = 1000
CONFIDENCE_LEVEL = 0.95

# Libellés et couleurs des catégories dans les graphiques (ordre fixe : une
# catégorie garde sa couleur d'un graphique à l'autre). Palette vérifiée pour
# les daltonismes ; les contrastes faibles sont compensés par des étiquettes.
CATEGORY_LABELS: dict[str, str] = {
    "pietons": "Piétons",
    "deux_roues": "Vélos",
    "deux_roues_motorises": "Deux-roues motorisés",
    "vehicules_legers": "Véhicules légers",
    "bus": "Bus",
    "camions": "Camions",
}
CATEGORY_COLORS: dict[str, str] = {
    "pietons": "#257de0",
    "deux_roues": "#f47230",
    "deux_roues_motorises": "#00b894",
    "vehicules_legers": "#f2a600",
    "bus": "#ee7fac",
    "camions": "#008a17",
}
