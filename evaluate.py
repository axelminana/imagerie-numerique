"""Évaluation du pipeline sur le jeu annoté à la main (responsable : R4).

Compare les sorties d'une ou plusieurs zones (filter.csv, filter_variants.csv,
detections.csv, report.csv) avec annotations/annotations.csv
(colonnes : config.ANNOTATION_COLUMNS).

Rappel (section 6.7 du plan) : la moitié « reglage » du jeu annoté sert à
choisir les seuils, la moitié « test » à l'évaluation finale. Les images de
test ne servent jamais à régler.

Exemples :
    # noms affichés facultatifs : --names "Carrefour des pistes" "Place du Dam"
    # choisir la question BLIP-2 et le seuil CLIP sur la partie réglage
    python evaluate.py --zones data/carrefour_pistes data/damsplatz --split reglage

    # évaluation finale, une fois les réglages figés dans config.py
    python evaluate.py --zones data/carrefour_pistes data/damsplatz --split test

Produit dans le dossier de sortie (evaluation/ par défaut), pour la partie choisie :
    - accord_annotateurs.csv : accord entre annotateurs sur les images annotées deux fois ;
    - filtre_<split>.csv : précision, rappel et F1 du filtre, par zone et toutes zones ;
    - variantes_filtre_<split>.csv : les mêmes mesures pour chaque question BLIP-2
      et pour une gamme de seuils CLIP (si filter_variants.csv existe) ;
    - comptes_<split>.csv : erreur sur les comptes et sur les parts modales, par catégorie ;
    - stationnes_<split>.csv : erreur sur le nombre de véhicules stationnés ;
    - parts_annote_pipeline_<split>.png : parts modales annotées et prédites, par zone ;
    - resume_<split>.txt : résumé lisible de tout ce qui précède.

Les images annotées deux fois sont fusionnées : décision « garder » à la
majorité (« oui » en cas d'égalité, la consigne demandant de garder les routes
vides) et comptes moyennés entre les annotateurs qui ont gardé l'image.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
from filtering import VARIANT_COLUMNS, blip2_keep, clip_keep

log = logging.getLogger(__name__)

ANNOTATIONS_PATH = Path("annotations") / "annotations.csv"
DEFAULT_OUT = Path("evaluation")
COUNT_COLUMNS: list[str] = config.CATEGORIES + ["stationnes"]
CLIP_THRESHOLDS: list[float] = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]
ALL_ZONES = "toutes zones"


# ---------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------
def _is_true(series: pd.Series) -> pd.Series:
    """Colonne booléenne lue depuis un CSV ("True", "False" ou vide)."""
    return series.fillna("").astype(str).str.strip().str.lower() == "true"


def _read(path: Path, step: str) -> pd.DataFrame:
    """Lit un CSV du pipeline en texte, avec un message clair s'il manque."""
    if not Path(path).exists():
        raise RuntimeError(f"{path} introuvable : lancez d'abord l'étape {step}.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def read_annotation_rows(annotations_csv: Path) -> pd.DataFrame:
    """Lignes brutes du jeu annoté (une par image et par annotateur), vérifiées.

    keep devient un booléen et les comptes des nombres (NaN si l'image est rejetée).
    """
    rows = _read(Path(annotations_csv), "annotation (prepare_annotation.py --merge)")
    missing = [c for c in config.ANNOTATION_COLUMNS if c not in rows.columns]
    if missing:
        raise RuntimeError(f"{annotations_csv} : colonnes manquantes {missing}")
    if not rows["image_id"].str.fullmatch(r"\d+").all():
        bad = rows.loc[~rows["image_id"].str.fullmatch(r"\d+"), "image_id"].head(3).tolist()
        raise RuntimeError(f"{annotations_csv} : identifiants d'image invalides, par exemple {bad} "
                           "(Excel les a peut-être mis en notation scientifique)")

    keep = rows["keep"].str.strip().str.lower()
    unknown = rows.loc[~keep.isin(["oui", "non"]), "image_id"].tolist()
    if unknown:
        log.warning("%d ligne(s) sans keep oui/non ignorée(s) : %s", len(unknown), unknown[:5])
    rows = rows[keep.isin(["oui", "non"])].copy()
    rows["keep"] = rows["keep"].str.strip().str.lower() == "oui"
    for column in COUNT_COLUMNS:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
        rows.loc[~rows["keep"], column] = np.nan
    incomplete = rows.loc[rows["keep"] & rows[COUNT_COLUMNS].isna().any(axis=1), "image_id"]
    if len(incomplete):
        log.warning("%d image(s) gardée(s) avec des comptes vides : %s",
                    len(incomplete), incomplete.tolist()[:5])
    return rows


def load_annotations(annotations_csv: Path, split: str | None = None) -> pd.DataFrame:
    """Une ligne par image annotée (index : image_id), doubles fusionnés.

    Colonnes : split, keep, un compte par catégorie, stationnes, n_annotateurs.
    Si split est donné, seules les images de cette partie sont gardées.
    """
    rows = read_annotation_rows(annotations_csv)
    groups = rows.groupby("image_id", sort=True)
    splits = groups["split"].agg(lambda s: s.iloc[0])
    if (groups["split"].nunique() > 1).any():
        raise RuntimeError("Une même image apparaît dans les parties reglage et test.")
    votes = groups["keep"].mean()
    table = pd.DataFrame({"split": splits, "keep": votes >= 0.5})
    # comptes : moyenne des annotateurs qui ont gardé l'image (NaN ignorés)
    table = table.join(groups[COUNT_COLUMNS].mean())
    table["n_annotateurs"] = groups.size()
    table.loc[~table["keep"], COUNT_COLUMNS] = np.nan
    if split is not None:
        table = table[table["split"] == split]
    return table


def annotator_agreement(annotations_csv: Path) -> pd.DataFrame:
    """Accord entre annotateurs sur les images annotées par deux personnes.

    Une ligne pour la décision keep (part d'accord), puis une ligne par compte :
    écart absolu moyen entre les deux annotateurs, part d'images où ils donnent
    exactement le même nombre, et moyenne par image (pour situer l'écart).
    Les comptes ne sont comparés que sur les images gardées par les deux.
    """
    rows = read_annotation_rows(annotations_csv)
    doubles = rows[rows.groupby("image_id")["image_id"].transform("size") == 2]
    doubles = doubles.sort_values(["image_id", "annotateur"])
    first = doubles.groupby("image_id").nth(0).set_index("image_id")
    second = doubles.groupby("image_id").nth(1).set_index("image_id")
    if first.empty:
        return pd.DataFrame(columns=["mesure", "n_images", "accord", "ecart_moyen", "moyenne"])

    records = [{"mesure": "keep", "n_images": len(first),
                "accord": float((first["keep"] == second["keep"]).mean()),
                "ecart_moyen": np.nan, "moyenne": np.nan}]
    both = first["keep"] & second["keep"]
    a, b = first.loc[both, COUNT_COLUMNS], second.loc[both, COUNT_COLUMNS]
    for column in COUNT_COLUMNS:
        gap = (a[column] - b[column]).abs()
        records.append({"mesure": column, "n_images": int(gap.notna().sum()),
                        "accord": float((gap == 0).mean()), "ecart_moyen": float(gap.mean()),
                        "moyenne": float(((a[column] + b[column]) / 2).mean())})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Filtre
# ---------------------------------------------------------------------------
def binary_metrics(predicted: pd.Series, truth: pd.Series) -> dict:
    """Mesures de la décision « garder » (classe positive : image gardée).

    La spécificité est la part des images à rejeter qui sont bien rejetées : avec
    très peu d'images à rejeter dans le jeu annoté, elle repose sur peu de cas.
    """
    predicted, truth = predicted.astype(bool), truth.astype(bool)
    tp = int((predicted & truth).sum())
    fp = int((predicted & ~truth).sum())
    fn = int((~predicted & truth).sum())
    tn = int((~predicted & ~truth).sum())

    def ratio(num: int, den: int) -> float:
        return num / den if den else float("nan")

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall and not np.isnan(precision + recall) else float("nan"))
    return {"n_images": tp + fp + fn + tn, "a_garder": tp + fn, "a_rejeter": fp + tn,
            "vrais_gardes": tp, "faux_gardes": fp, "faux_rejets": fn, "vrais_rejets": tn,
            "precision": precision, "rappel": recall, "f1": f1,
            "specificite": ratio(tn, tn + fp), "exactitude": ratio(tp + tn, tp + fp + fn + tn)}


def _filter_table(filter_csv: Path, annotations: pd.DataFrame) -> pd.DataFrame:
    """Décision du filtre et vérité annotée pour les images annotées de la zone."""
    filtered = _read(Path(filter_csv), "filter").set_index("image_id")
    common = annotations.index.intersection(filtered.index)
    return pd.DataFrame({"predit": _is_true(filtered.loc[common, "keep"]),
                         "annote": annotations.loc[common, "keep"].astype(bool)})


def evaluate_filter(filter_csv: Path, annotations_csv: Path, split: str) -> dict:
    """Précision, rappel et F1 de la décision « garder » (voir binary_metrics)."""
    table = _filter_table(filter_csv, load_annotations(annotations_csv, split))
    return binary_metrics(table["predit"], table["annote"])


def variant_decisions(variants: pd.DataFrame) -> dict[str, pd.Series]:
    """Décision de chaque variante du filtre, à partir de filter_variants.csv.

    Variantes : chaque question BLIP-2 seule, chaque question avec la question de
    rejet, et CLIP pour chaque seuil de CLIP_THRESHOLDS.
    """
    decisions: dict[str, pd.Series] = {}
    questions = [c for c in VARIANT_COLUMNS if c.startswith("blip2_q")]
    for column in questions:
        if column not in variants or (variants[column] == "").all():
            continue
        decisions[column] = variants[column].map(lambda a: blip2_keep(a))
        if "blip2_reject" in variants and (variants["blip2_reject"] != "").any():
            decisions[f"{column} + rejet"] = pd.Series(
                [blip2_keep(a, r) for a, r in zip(variants[column], variants["blip2_reject"])],
                index=variants.index)
    if "clip_score" in variants and (variants["clip_score"] != "").any():
        scores = pd.to_numeric(variants["clip_score"], errors="coerce")
        for threshold in CLIP_THRESHOLDS:
            decisions[f"clip >= {threshold:.2f}"] = scores.map(
                lambda s, t=threshold: bool(s == s and clip_keep(s, t)))
    return decisions


def _variants_table(variants_csv: Path, annotations: pd.DataFrame) -> pd.DataFrame:
    """Une colonne de décision par variante, plus la vérité, pour les images annotées."""
    variants = _read(Path(variants_csv), "filter --variants").set_index("image_id")
    common = annotations.index.intersection(variants.index)
    table = pd.DataFrame(variant_decisions(variants.loc[common]), index=common)
    table["annote"] = annotations.loc[common, "keep"].astype(bool)
    return table


def evaluate_variants(variants_csv: Path, annotations_csv: Path,
                      split: str = "reglage") -> pd.DataFrame:
    """Mesures de chaque variante du filtre (une ligne par variante)."""
    table = _variants_table(variants_csv, load_annotations(annotations_csv, split))
    return _variant_metrics(table)


def _variant_metrics(table: pd.DataFrame) -> pd.DataFrame:
    """Applique binary_metrics à chaque colonne de décision de table."""
    records = [{"variante": name, **binary_metrics(table[name], table["annote"])}
               for name in table.columns if name not in ("annote", "zone")]
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Comptes
# ---------------------------------------------------------------------------
def count_errors(predicted: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Erreur par catégorie entre deux tableaux image x catégorie alignés.

    Colonnes : total annoté et prédit, écart relatif sur le total, erreur absolue
    moyenne par image (MAE), biais moyen par image (prédit - annoté, positif si
    le pipeline compte trop), et parts modales annotée et prédite.
    """
    records = []
    total_truth = truth[config.CATEGORIES].to_numpy().sum()
    total_pred = predicted[config.CATEGORIES].to_numpy().sum()
    for category in config.CATEGORIES:
        t, p = truth[category], predicted[category]
        records.append({
            "categorie": category, "n_images": len(t),
            "total_annote": float(t.sum()), "total_predit": float(p.sum()),
            "ecart_total": (p.sum() - t.sum()) / t.sum() if t.sum() else float("nan"),
            "mae": float((p - t).abs().mean()), "biais": float((p - t).mean()),
            "part_annotee": t.sum() / total_truth if total_truth else float("nan"),
            "part_predite": p.sum() / total_pred if total_pred else float("nan"),
        })
    return pd.DataFrame(records)


def _counts_table(report_csv: Path, annotations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Comptes prédits et annotés alignés, sur les images gardées par le filtre ET
    par les annotateurs (les erreurs du filtre sont mesurées à part)."""
    report = _read(Path(report_csv), "report")
    report.index = report["image"].map(lambda name: Path(name).stem)
    kept = annotations[annotations["keep"]]
    common = kept.index.intersection(report.index)
    predicted = report.loc[common, config.CATEGORIES].apply(pd.to_numeric, errors="coerce").fillna(0)
    return predicted, kept.loc[common, config.CATEGORIES]


def evaluate_counts(report_csv: Path, annotations_csv: Path, split: str) -> pd.DataFrame:
    """Erreur absolue moyenne et biais moyen par catégorie (voir count_errors)."""
    predicted, truth = _counts_table(report_csv, load_annotations(annotations_csv, split))
    return count_errors(predicted, truth)


# ---------------------------------------------------------------------------
# Stationnés
# ---------------------------------------------------------------------------
def _parked_table(detections_csv: Path, filter_csv: Path,
                  annotations: pd.DataFrame) -> pd.DataFrame:
    """Par image gardée (filtre et annotateurs) : stationnés prédits et annotés,
    et nombre total de véhicules (circulation + stationnés) prédits et annotés.

    Le total de véhicules ne dépend pas du tri stationné / en circulation : il
    mesure la détection seule, ce qui permet de séparer les deux sources d'erreur.
    """
    detections = _read(Path(detections_csv), "detect")
    filtered = _read(Path(filter_csv), "filter")
    processed = set(filtered.loc[_is_true(filtered["keep"]), "image_id"])
    kept = annotations[annotations["keep"]]
    images = [i for i in kept.index if i in processed]

    vehicles = detections[detections["category"].isin(config.VEHICLE_CATEGORIES)
                          & ~_is_true(detections["is_rider"])]
    total = vehicles.groupby("image_id").size().reindex(images, fill_value=0)
    parked = (vehicles[_is_true(vehicles["parked"])].groupby("image_id").size()
              .reindex(images, fill_value=0))
    truth = kept.loc[images]
    methods = sorted(set(vehicles["parked_method"]) - {""})
    return pd.DataFrame({
        "stationnes_predits": parked, "stationnes_annotes": truth["stationnes"],
        "vehicules_predits": total,
        "vehicules_annotes": truth[config.VEHICLE_CATEGORIES].sum(axis=1) + truth["stationnes"],
        "methode": ", ".join(methods) or "aucune",
    }, index=images)


def parked_errors(table: pd.DataFrame) -> dict:
    """Mesures du tri des stationnés et de la détection des véhicules."""
    out: dict = {"n_images": len(table),
                 "methode": ", ".join(sorted(set(table["methode"]))) if len(table) else ""}
    for name in ("stationnes", "vehicules"):
        p, t = table[f"{name}_predits"], table[f"{name}_annotes"]
        out.update({f"{name}_annotes": float(t.sum()), f"{name}_predits": float(p.sum()),
                    f"{name}_mae": float((p - t).abs().mean()) if len(t) else float("nan"),
                    f"{name}_biais": float((p - t).mean()) if len(t) else float("nan")})
    return out


def evaluate_parked(detections_csv: Path, annotations_csv: Path, split: str,
                    filter_csv: Path | None = None) -> dict:
    """Comparaison du nombre de véhicules stationnés prédits et annotés.

    filter_csv vaut par défaut le filter.csv du même dossier que detections_csv.
    """
    detections_csv = Path(detections_csv)
    filter_csv = filter_csv or detections_csv.parent / config.FILTER_FILE
    table = _parked_table(detections_csv, filter_csv, load_annotations(annotations_csv, split))
    return parked_errors(table)


# ---------------------------------------------------------------------------
# Enchaînement sur plusieurs zones
# ---------------------------------------------------------------------------
def _per_zone(zone_dirs: list[Path], build, *files: str) -> pd.DataFrame | None:
    """Construit une table par zone avec build(*chemins) et les réunit (colonne zone).

    Les zones où un des fichiers manque sont ignorées avec un avertissement.
    """
    tables = []
    for zone_dir in zone_dirs:
        paths = [zone_dir / name for name in files]
        absent = [p for p in paths if not p.exists()]
        if absent:
            log.warning("%s : %s absent, partie ignorée pour cette zone", zone_dir.name, absent[0].name)
            continue
        table = build(*paths)
        if isinstance(table, tuple):
            table = pd.concat([table[0].add_suffix("_predit"), table[1].add_suffix("_annote")], axis=1)
        table["zone"] = zone_dir.name
        tables.append(table)
    return pd.concat(tables) if tables else None


def _by_zone(table: pd.DataFrame, metrics) -> pd.DataFrame:
    """Applique metrics à chaque zone puis à toutes les zones réunies."""
    parts = [(zone, table[table["zone"] == zone]) for zone in sorted(table["zone"].unique())]
    parts.append((ALL_ZONES, table))
    frames = []
    for zone, part in parts:
        result = metrics(part)
        frame = result if isinstance(result, pd.DataFrame) else pd.DataFrame([result])
        frame.insert(0, "zone", zone)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _split_counts(table: pd.DataFrame) -> pd.DataFrame:
    """count_errors sur une table où prédit et annoté sont côte à côte."""
    predicted = table[[f"{c}_predit" for c in config.CATEGORIES]]
    truth = table[[f"{c}_annote" for c in config.CATEGORIES]]
    predicted.columns = truth.columns = config.CATEGORIES
    return count_errors(predicted, truth)


def _fmt(value: float, percent: bool = False) -> str:
    """Nombre lisible pour le résumé (tiret si non défini)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    return f"{100 * value:.0f} %" if percent else f"{value:.2f}"


def summary(results: dict[str, pd.DataFrame], split: str) -> str:
    """Texte lisible résumant les mesures, pour la console et resume_<split>.txt."""
    lines = [f"ÉVALUATION SUR LA PARTIE « {split} »", ""]
    agreement = results.get("accord")
    if agreement is not None and len(agreement):
        lines.append(f"Accord entre annotateurs ({int(agreement.iloc[0]['n_images'])} images en double)")
        lines.append(f"  keep : {_fmt(agreement.iloc[0]['accord'], True)} d'accord")
        for _, row in agreement.iloc[1:].iterrows():
            lines.append(f"  {row['mesure']:<22} écart moyen {_fmt(row['ecart_moyen'])} "
                         f"(moyenne {_fmt(row['moyenne'])}), identiques {_fmt(row['accord'], True)}")
        lines.append("")
    filt = results.get("filtre")
    if filt is not None:
        lines.append("Filtre (classe positive : image gardée)")
        for _, row in filt.iterrows():
            lines.append(f"  {row['zone']:<18} n={row['n_images']:<4} précision {_fmt(row['precision'])} "
                         f"rappel {_fmt(row['rappel'])} F1 {_fmt(row['f1'])} "
                         f"rejets corrects {row['vrais_rejets']}/{row['a_rejeter']}")
        lines.append("")
    variants = results.get("variantes")
    if variants is not None:
        pooled = variants[variants["zone"] == ALL_ZONES].sort_values(
            ["f1", "specificite"], ascending=False)
        lines.append("Variantes du filtre, toutes zones, les 5 meilleures par F1")
        for _, row in pooled.head(5).iterrows():
            lines.append(f"  {row['variante']:<22} précision {_fmt(row['precision'])} "
                         f"rappel {_fmt(row['rappel'])} F1 {_fmt(row['f1'])} "
                         f"rejets corrects {row['vrais_rejets']}/{row['a_rejeter']}")
        lines.append("")
    counts = results.get("comptes")
    if counts is not None:
        lines.append("Comptes (images gardées par le filtre et les annotateurs)")
        for zone in counts["zone"].unique():
            part = counts[counts["zone"] == zone]
            lines.append(f"  {zone} ({int(part['n_images'].iloc[0])} images)")
            for _, row in part.iterrows():
                lines.append(f"    {row['categorie']:<22} annoté {row['total_annote']:>6.0f}  "
                             f"prédit {row['total_predit']:>6.0f}  MAE {_fmt(row['mae'])}  "
                             f"biais {row['biais']:+.2f}  part {_fmt(row['part_annotee'], True)} "
                             f"-> {_fmt(row['part_predite'], True)}")
        lines.append("")
    parked = results.get("stationnes")
    if parked is not None:
        lines.append("Stationnés et détection des véhicules")
        for _, row in parked.iterrows():
            lines.append(f"  {row['zone']:<18} méthode {row['methode']:<10} stationnés annotés "
                         f"{row['stationnes_annotes']:.0f}, prédits {row['stationnes_predits']:.0f} "
                         f"(MAE {_fmt(row['stationnes_mae'])}) ; véhicules au total annotés "
                         f"{row['vehicules_annotes']:.0f}, détectés {row['vehicules_predits']:.0f}")
        lines.append("")
    return "\n".join(lines)


def plot_shares_vs_annotations(counts: pd.DataFrame, path: Path, split: str) -> None:
    """Pour chaque zone, deux barres empilées à 100 % : parts modales annotées et
    parts modales du pipeline, sur les mêmes images (comptes_<split>.csv)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analysis import GRID, TEXT_DARK, TEXT_MUTED, _label_color, _style_axes

    zones = [z for z in dict.fromkeys(counts["zone"]) if z != ALL_ZONES] + [ALL_ZONES]
    rows = [(zone, kind) for zone in zones for kind in ("annotée", "pipeline")]
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.42 * len(rows) + 0.25 * len(zones)), dpi=150)
    ypos, labels, y = [], [], 0.0
    for zone in zones:
        part = counts[counts["zone"] == zone].set_index("categorie")
        n = int(part["n_images"].iloc[0])
        for kind, column in (("annotée", "part_annotee"), ("pipeline", "part_predite")):
            left = 0.0
            for category in config.CATEGORIES:
                share = float(part.loc[category, column]) if category in part.index else 0.0
                if not share or np.isnan(share):
                    continue
                color = config.CATEGORY_COLORS[category]
                ax.barh(y, share, left=left, height=0.7, color=color, edgecolor="#ffffff", linewidth=1.5)
                if share >= 0.06:
                    ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center",
                            fontsize=8, color=_label_color(color))
                left += share
            ypos.append(y)
            labels.append(f"{zone} ({n} images), {kind}" if kind == "annotée" else kind)
            y += 0.8
        y += 0.5                                   # espace entre deux zones
    handles = [plt.Rectangle((0, 0), 1, 1, color=config.CATEGORY_COLORS[c]) for c in config.CATEGORIES]
    ax.legend(handles, [config.CATEGORY_LABELS[c] for c in config.CATEGORIES], ncol=3,
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=9,
              labelcolor=TEXT_DARK)
    ax.set_yticks(ypos, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style_axes(ax)
    ax.set_title(f"Parts modales : annotation à la main et pipeline (partie « {split} »)",
                 loc="left", fontsize=11, color=TEXT_DARK)
    fig.text(0.01, 0.005, "Usagers en circulation, sur les images gardées par le filtre et par les annotateurs.",
             fontsize=7.5, color=TEXT_MUTED)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run(zone_dirs: list[Path], annotations_csv: Path, split: str,
        out_dir: Path = DEFAULT_OUT, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Calcule toutes les mesures disponibles et les écrit dans out_dir.

    names donne le nom affiché de chaque zone (par défaut, le nom de son dossier).
    """
    zone_dirs = [Path(z) for z in zone_dirs]
    if names is not None and len(names) != len(zone_dirs):
        raise RuntimeError("--names doit donner autant de noms que --zones")
    annotations = load_annotations(annotations_csv, split)
    if annotations.empty:
        raise RuntimeError(f"Aucune image annotée dans la partie {split!r}.")
    log.info("%d image(s) annotée(s) dans la partie %s, dont %d à garder",
             len(annotations), split, int(annotations["keep"].sum()))
    if split == "test":
        log.info("Partie test : ne pas modifier les réglages d'après ces résultats.")

    results: dict[str, pd.DataFrame] = {"accord": annotator_agreement(annotations_csv)}

    table = _per_zone(zone_dirs, lambda f: _filter_table(f, annotations), config.FILTER_FILE)
    if table is not None:
        results["filtre"] = _by_zone(table, lambda t: binary_metrics(t["predit"], t["annote"]))

    table = _per_zone(zone_dirs, lambda f: _variants_table(f, annotations), config.FILTER_VARIANTS_FILE)
    if table is not None:
        results["variantes"] = _by_zone(table, _variant_metrics)

    table = _per_zone(zone_dirs, lambda f: _counts_table(f, annotations), config.REPORT_FILE)
    if table is not None:
        results["comptes"] = _by_zone(table, _split_counts)

    table = _per_zone(zone_dirs, lambda d, f: _parked_table(d, f, annotations),
                      config.DETECTIONS_FILE, config.FILTER_FILE)
    if table is not None:
        results["stationnes"] = _by_zone(table, parked_errors)

    if names:
        labels = {z.name: n for z, n in zip(zone_dirs, names)}
        for key, frame in results.items():
            if "zone" in frame:
                frame["zone"] = frame["zone"].replace(labels)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"accord": "accord_annotateurs.csv", "filtre": f"filtre_{split}.csv",
             "variantes": f"variantes_filtre_{split}.csv", "comptes": f"comptes_{split}.csv",
             "stationnes": f"stationnes_{split}.csv"}
    for key, frame in results.items():
        frame.to_csv(out_dir / files[key], index=False, encoding="utf-8", float_format="%.4f")
    if "comptes" in results:
        plot_shares_vs_annotations(results["comptes"], out_dir / f"parts_annote_pipeline_{split}.png", split)
    text = summary(results, split)
    (out_dir / f"resume_{split}.txt").write_text(text, encoding="utf-8")
    print(text)
    log.info("Résultats dans %s", out_dir)
    return results


def main(argv: list[str] | None = None) -> int:
    """Affiche et enregistre les mesures de qualité d'une ou plusieurs zones."""
    parser = argparse.ArgumentParser(description="Évaluation sur le jeu annoté.")
    parser.add_argument("--zones", "--zone", dest="zones", type=Path, nargs="+", required=True,
                        help="dossier(s) des zones, par exemple data/carrefour_pistes data/damsplatz")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_PATH)
    parser.add_argument("--split", choices=("reglage", "test"), default="test")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="dossier des résultats (défaut : %(default)s)")
    parser.add_argument("--names", nargs="+", default=None,
                        help="nom affiché de chaque zone, dans l'ordre de --zones")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    try:
        run(args.zones, args.annotations, args.split, args.out, args.names)
    except RuntimeError as error:
        log.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
