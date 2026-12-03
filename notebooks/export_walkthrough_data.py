"""Collect the small tables that project_walkthrough.py shows into notebooks/walkthrough_data/.

The sweeps write their results to logs/, which is not part of the repository.
This script copies the summaries, per-fold scores, confusion matrices and
diagnostics the walkthrough needs, so that the notebook runs from the
repository alone. Only aggregates are exported, no competition data.

models.csv lists one row per model variant of the sweeps: a sweep that only
changes a setting (a weight, a gene count, a temperature) gives the variant's
best setting and, if it differs, the submitted one. Screens on one to three
scANVI seeds are left out, because their scores are not comparable with those
of the full pipeline, and so are re-scorings and choices among trained models
that were not submitted.
"""

import json
import re
import shutil

import numpy as np
import pandas as pd

from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.paths import LOGS_DIR, METRICS_DIR, REPO_ROOT, SWEEP_OUTPUT_DIR

OUT = REPO_ROOT / "notebooks" / "walkthrough_data"
SWEEPS = [
    "2026_11_20_logreg_prior_baseline",
    "2026_11_20_wcls_deconvolution",
    "2026_11_20_scanvi_ensemble",
    "2026_11_20_blend_smoothing",
    "2026_11_20_scanvi_seeds",
    "2026_11_20_signature_sharpness",
    "2026_11_20_group_specialist",
    "2026_11_27_bulk_members",
    "2026_12_01_booster_tnk",
    "2026_12_01_averaged_tnk_expert",
]
# nested configurations that are spelled out in the label and other columns already
NESTED_COLUMNS = ["logreg", "scanvi", "bulk", "simulation", "correction"]
FOLD_COLUMNS = ["S", "cell_term", "bulk_term", "accuracy", "macro_f1"]
CONFUSIONS = {
    "baseline": "2026_11_20_logreg_prior_baseline/hvg2000_C1.0_std1_emnone",
    "scanvi_blend": "2026_11_20_scanvi_ensemble/scanvi_hvg2000_lat30_w0.6",
}
SELECTED_CELLS = SWEEP_OUTPUT_DIR / "2026_12_01_averaged_tnk_expert" / "bagged_w0.5_cells.npz"
SELECTED_BULK = SWEEP_OUTPUT_DIR / "2026_11_27_bulk_members" / "wcls+trim0.3+learner_x3"
SELECTED_FILE = LOGS_DIR / "submission9.csv"
TNK_STAGES = {
    "bulk ensemble (4)": SWEEP_OUTPUT_DIR / "2026_12_01_booster_tnk" / "base_cells.npz",
    "booster T/NK split (6)": SWEEP_OUTPUT_DIR
    / "2026_12_01_booster_tnk"
    / "booster_split_cells.npz",
    "averaged expert, 50 % (9)": SELECTED_CELLS,
}

# (sweep, label): (submission number, public Kaggle score)
SUBMISSIONS = {
    ("2026_11_21_scanvi_15_seeds", "seeds15_w0.8_beta0.25"): (1, 0.05274),
    ("2026_11_24_arches_15_seeds", "current_best"): (2, 0.05354),
    ("2026_11_24_arches_15_seeds", "arches_w0.9_beta0.4"): (3, 0.05556),
    ("2026_11_27_bulk_members", "wcls+trim0.3+learner_x3"): (4, 0.05176),
    ("2026_12_01_pericyte_rule", "replace_q0.9"): (5, 0.05199),
    ("2026_12_01_booster_tnk", "tnk_split_share1.0"): (6, 0.04941),
    ("2026_12_01_tnk_relative_expert", "relative_tree_w0.3"): (7, 0.04578),
    ("2026_12_01_lineage_specialists", "combined_tnk_myo0.3_fib_myo0.5_tnk_b0.3"): (8, 0.04585),
    ("2026_12_01_averaged_tnk_expert", "bagged_w0.5"): (9, 0.04457),
}

STRESS = {
    "none": "stress genes kept",
    "zstress": "z-scored stress feature",
    "drop-curated": "curated stress genes dropped",
    "drop-oflanagan2019": "O'Flanagan 2019 stress genes dropped",
}
TNK_REFERENCES = {
    "absolute": "values only",
    "ranks_only": "ranks only",
    "depth": "ranks within library-size quartiles",
    "balance": "ranks at both ends of a module axis",
    "two_anchors": "both rank references",
    "brier_tree": "trees fit to the Brier score",
    "brier_tree_patient_balanced": "trees fit to the Brier score, patients weighted equally",
}
BULK_MEMBERS = {
    "wcls": "W-CLS",
    "trim0.3": "trimmed-bias W-CLS",
    "learner_x3": "pseudobulk networks",
}
BULK_NOISE = {
    "bias_median_polish": "gene bias with bulk offsets (median polish)",
    "bias_poisson": "gene bias with bulk offsets (Poisson)",
    "gls_bulk": "correlated residuals of the training bulks",
    "gls_sample": "correlated residuals of the training samples",
    "within_type": "correlated noise within cell types",
}


def scanvi_ensemble(label: str) -> str | None:
    if not label.startswith("scanvi"):
        return None
    return "scANVI alone (1 seed)" if label.endswith("_w1.0") else "scANVI + LR blend (1 seed)"


def signature_sharpness(label: str) -> str | None:
    if label == "blend_sigT1_lam0":
        return None
    source = {"blend": "blend", "logreg": "LR", "scanvi": "scANVI"}[label.split("_")[0]]
    return f"sharpened signature weights ({source} cells, 1 seed)"


def group_specialist(label: str) -> str | None:
    if label == "base":
        return None
    group = "T, NK, Myo and Fibroblasts" if label.startswith("lymfib") else "T, NK, Myo"
    modules = " with module scores" if "_mod1_" in label else ""
    return f"+ group specialist ({group}){modules}, 5 seeds"


def scanvi_15_seeds(label: str) -> str | None:
    if label.startswith("seeds15"):
        return "15 scANVI seeds + LR + group specialist (s1)"
    return None


def celltypist_features(label: str) -> str | None:
    if label.startswith("ct-none_w0_cytofeat0"):
        return None
    member, features = not label.startswith("ct-none"), label.endswith("cytofeat1")
    if member and features:
        return "CellTypist scores as blend member and cytotoxic-specialist features"
    if member:
        return "CellTypist scores as blend member"
    return "CellTypist features for the cytotoxic specialist"


def cytotoxic_specialist(label: str) -> str | None:
    if label == "current_best":
        return None
    position, gate = label.split("_")[:2]
    place = "after" if position == "after" else "in place of"
    return f"cytotoxic NK vs T specialist {place} the group specialist, {gate} CD3 gate"


def specialist_genes(label: str) -> str:
    genes = {"gall": "all genes", "ghvg": "2000 HVGs"}.get(label.split("_")[0], "Wilcoxon genes")
    return f"group specialist on {genes}, C and β re-tuned (15 seeds)"


def stress_free_specialists(label: str) -> str:
    group = label.split("_")[0].removeprefix("group-")
    return f"specialists with {STRESS[group]} in the group specialist"


def arches_15_seeds(label: str) -> str | None:
    if label == "current_best":
        return "development pipeline s2 (stress feature, cytotoxic specialist)"
    if label.startswith("arches") and not label.endswith("p7ref"):
        return "scArches architecture, 15 seeds"
    return None


def target_adaptation(label: str) -> str | None:
    if label == "reference":
        return None
    if label.startswith("pseudo"):
        return "per-patient pseudo-label refit of the LR"
    part = {"shift": "LR", "shift_all": "LR and specialists", "shift_specialists": "specialists"}
    target = part[re.sub(r"_gamma[\d.]+$", "", label)]
    return f"composition-unexplained shift removed ({target})"


def patient_bagging(label: str) -> str | None:
    if not label.startswith("bag") or "p7ref" in label:
        return None
    part = {"logreg": "LR", "specialists": "specialists", "all": "LR and specialists"}
    return f"training-patient bagging of the {part[label.split('_')[1]]}"


def bulk_members(label: str) -> str | None:
    if label == "wcls":
        return None
    members = [BULK_MEMBERS[m] for m in label.split("+")]
    return "bulk: " + (" + ".join(members) if len(members) > 1 else f"{members[0]} alone")


def pericyte_rule(label: str) -> str | None:
    if label == "s1":
        return None
    mode = (
        "within the stromal mass" if label.startswith("within") else "in place of the distribution"
    )
    return f"fixed Myofibroblast share for pericyte-like cells, {mode}"


def booster_tnk(label: str) -> str | None:
    if label.startswith("blend_share") and label != "blend_share0.0":
        return "gene booster in place of the LR in the whole blend"
    if label.startswith("tnk_split") and label != "tnk_split_share0.0":
        return "booster T/NK split"
    return None


def tnk_marker_booster(label: str) -> str | None:
    return None if label == "marker_tree_w0.0" else "+ T vs NK tree expert on marker genes"


def bulk_noise_models(label: str) -> str | None:
    if label in ("wcls", "ensemble"):
        return None
    model = re.sub(r"_(\d+\.\d+|nested)", "", label)
    if model.endswith("_in_ensemble"):
        return f"bulk: {BULK_NOISE[model.removesuffix('_in_ensemble')]} in place of W-CLS"
    if model.endswith("_mean_with_ensemble"):
        return (
            f"bulk: {BULK_NOISE[model.removesuffix('_mean_with_ensemble')]}, mean with the ensemble"
        )
    return f"bulk: {BULK_NOISE[model]} alone"


def tnk_relative_expert(label: str) -> str | None:
    if label == "tree_w0.0":
        return None
    name = label.rsplit("_", 1)[0]
    if name == "relative_kernel":
        return "+ relative T/NK expert: kernel logistic regression"
    tree = {"relative_tree": "tree", "tree": "tree", "boundary_tree": "boundary-weighted tree"}
    return f"+ relative T/NK expert: {tree[name]}"


def averaged_tnk_expert(label: str) -> str | None:
    if label.startswith("tree_") and "logreg" not in label:
        return tnk_relative_expert(label)
    if label == "bagged_w0.0":
        return None
    if label.startswith("bagged"):
        return "+ relative T/NK expert averaged over left-out patients"
    return "+ relative T/NK expert: tree and logistic regression"


def tnk_references(label: str) -> str:
    if label.startswith("shrinkage"):
        return "+ relative T/NK expert with fitted mixing weights"
    return f"+ relative T/NK expert: {TNK_REFERENCES[re.sub(r'_(added|instead).*', '', label)]}"


def lineage_specialists(label: str) -> str | None:
    if label.startswith("axis_"):
        pair = re.sub(r"_(w[\d.]+|held_out_weight)$", "", label.removeprefix("axis_"))
        pair = pair.replace("_vs_", " vs ").replace("_cells", "").replace("_", " ")
        return f"+ specialist for {pair}"
    if label.startswith("coarse"):
        return "+ coarse lineage expert"
    if label.startswith("split_myo"):
        return "+ lineage expert with two Myofibroblast states"
    if label != "combined_none":
        return "+ pairwise lineage specialists combined"
    return None


def bulk_update(label: str) -> str:
    part = "full" if label.startswith("full") else "conditional"
    return f"bulk rows updated from the relative-expert cells ({part})"


# For every sweep in models.csv: the model variant of a configuration label, or None if the
# configuration is not listed (a reference row of the sweep, or a re-scoring).
VARIANTS = {
    "2026_11_20_logreg_prior_baseline": lambda _: (
        "logistic regression; bulk = mean predicted cell distribution"
    ),
    "2026_11_20_wcls_deconvolution": lambda _: "logistic regression + W-CLS deconvolution",
    "2026_11_20_scanvi_ensemble": scanvi_ensemble,
    "2026_11_20_blend_smoothing": lambda _: "scANVI + LR blend with kNN smoothing (1 seed)",
    "2026_11_20_scanvi_seeds": lambda _: "scANVI seed average + LR blend",
    "2026_11_20_signature_sharpness": signature_sharpness,
    "2026_11_20_group_specialist": group_specialist,
    "2026_11_21_scanvi_15_seeds": scanvi_15_seeds,
    "2026_11_23_celltypist_features": celltypist_features,
    "2026_11_23_cytotoxic_specialist": cytotoxic_specialist,
    "2026_11_23_specialist_genes": specialist_genes,
    "2026_11_23_stress_free_specialists": stress_free_specialists,
    "2026_11_24_arches_15_seeds": arches_15_seeds,
    "2026_11_24_target_adaptation": target_adaptation,
    "2026_11_25_patient_bagging": patient_bagging,
    "2026_11_27_bulk_members": bulk_members,
    "2026_12_01_pericyte_rule": pericyte_rule,
    "2026_12_01_booster_tnk": booster_tnk,
    "2026_12_01_tnk_marker_booster": tnk_marker_booster,
    "2026_12_01_bulk_noise_models": bulk_noise_models,
    "2026_12_01_tnk_relative_expert": tnk_relative_expert,
    "2026_12_01_averaged_tnk_expert": averaged_tnk_expert,
    "2026_12_01_tnk_references": tnk_references,
    "2026_12_01_lineage_specialists": lineage_specialists,
    "2026_12_01_bulk_update": bulk_update,
}


def scores(sweep: str) -> pd.DataFrame:
    """Pooled scores and fold mean and SD of S of every configuration of a sweep."""
    rows = []
    for path in sorted((METRICS_DIR / sweep).glob("*.json")):
        payload = json.loads(path.read_text())
        if "S_pooled" not in payload.get("metrics", {}):
            continue
        folds = pd.read_csv(path.with_name(f"{path.stem}_folds.csv"), index_col=0)
        rows.append(
            {
                "sweep": sweep,
                "label": payload["label"],
                **{
                    key: payload["metrics"][key]
                    for key in ("S_pooled", "cell_term_pooled", "bulk_term_pooled")
                },
                "S_mean": folds["S"].mean(),
                "S_std": folds["S"].std(ddof=0),
            }
        )
    return pd.DataFrame(rows)


def export_models() -> None:
    table = pd.concat([scores(sweep) for sweep in VARIANTS], ignore_index=True)
    table["model"] = [VARIANTS[s](label) for s, label in zip(table["sweep"], table["label"])]
    table = table.dropna(subset=["model"])
    submitted = pd.Series(SUBMISSIONS)
    keys = list(zip(table["sweep"], table["label"]))
    table["submission"] = [submitted[k][0] if k in submitted else np.nan for k in keys]
    table["kaggle"] = [submitted[k][1] if k in submitted else np.nan for k in keys]
    best = table.loc[table.groupby("model")["S_pooled"].idxmin()]
    rows = pd.concat([best, table.dropna(subset=["submission"])]).drop_duplicates(
        ["sweep", "label"]
    )
    rows.sort_values("S_pooled").to_csv(OUT / "models.csv", index=False)


def export_sweeps() -> None:
    for sweep in SWEEPS:
        summary = pd.read_csv(METRICS_DIR / sweep / "summary.csv")
        summary = summary.drop(columns=[c for c in NESTED_COLUMNS if c in summary])
        summary.to_csv(OUT / "sweeps" / f"{sweep}.csv", index=False)

        folds = []
        for path in sorted((METRICS_DIR / sweep).glob("*_folds.csv")):
            table = pd.read_csv(path, index_col=0)[FOLD_COLUMNS]
            table.insert(0, "label", path.name.removesuffix("_folds.csv"))
            folds.append(table.rename_axis("fold").reset_index())
        pd.concat(folds).to_csv(OUT / "folds" / f"{sweep}.csv", index=False)


def selected_cells(path, sc) -> np.ndarray:
    with np.load(path) as stored:
        if not (stored["obs_names"] == np.asarray(sc.adata.obs_names)).all():
            raise ValueError(f"{path} is not in the order of the training cells")
        return stored["probs"]


def export_tnk_errors(sc) -> None:
    """Brier score of the true T and NK cells, out of fold, before and after the T/NK steps."""
    labels = sc.labels()
    rows = []
    for stage, path in TNK_STAGES.items():
        probs = selected_cells(path, sc)
        brier = ((probs - np.eye(len(CELL_TYPES))[labels]) ** 2).sum(axis=1)
        called = probs.argmax(axis=1)
        row = {"stage": stage}
        for name, other in (("T_cells", "NK_cells"), ("NK_cells", "T_cells")):
            true = labels == CELL_TYPES.index(name)
            row[f"Brier sum, {name}"] = brier[true].sum()
            row[f"{name} called {other}"] = int((called[true] == CELL_TYPES.index(other)).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "tnk_errors.csv", index=False)


def export_selected(sc, test_sc) -> None:
    """Compositions, confusion matrix and bulk errors of the selected submission."""
    train = pd.crosstab(sc.samples, sc.adata.obs["cell_type"].astype(str).to_numpy())
    train = train.reindex(columns=CELL_TYPES, fill_value=0)
    train.insert(0, "patient", pd.Series(sc.patients, index=sc.samples).groupby(level=0).first())
    train.rename_axis("sample").to_csv(OUT / "train_cell_counts.csv")

    probs = selected_cells(SELECTED_CELLS, sc)
    oof = pd.DataFrame(probs, columns=CELL_TYPES).groupby(sc.samples).mean()
    oof.rename_axis("sample").to_csv(OUT / "train_predicted_composition.csv")
    truth = pd.Categorical.from_codes(sc.labels(), CELL_TYPES)
    called = pd.Categorical.from_codes(probs.argmax(axis=1), CELL_TYPES)
    pd.crosstab(truth, called, dropna=False).rename_axis(None).rename_axis(None, axis=1).to_csv(
        OUT / "confusion" / "selected.csv"
    )

    submission = pd.read_csv(SELECTED_FILE).set_index("id")
    cells = submission.loc[test_sc.adata.obs_names, CELL_TYPES]
    composition = cells.groupby(test_sc.samples).mean()
    composition.insert(0, "n_cells", pd.Series(test_sc.samples).value_counts())
    composition.rename_axis("sample").to_csv(OUT / "test_predicted_composition.csv")

    bulk = load_bulk("train")
    predicted = pd.read_csv(SELECTED_BULK / "oof_bulk.csv", index_col=0)
    errors = (predicted[CELL_TYPES] - bulk.proportions.loc[predicted.index]) ** 2
    errors.insert(0, "sample", bulk.metadata.loc[errors.index, "sample"])
    errors.rename_axis("bulk").to_csv(OUT / "selected_bulk_squared_errors.csv")


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "sweeps").mkdir(parents=True)
    (OUT / "folds").mkdir()
    (OUT / "confusion").mkdir()

    export_sweeps()
    export_models()
    for name, run in CONFUSIONS.items():
        shutil.copy(SWEEP_OUTPUT_DIR / run / "confusion.csv", OUT / "confusion" / f"{name}.csv")

    sc, test_sc = load_single_cell("train"), load_single_cell("test")
    export_tnk_errors(sc)
    export_selected(sc, test_sc)


if __name__ == "__main__":
    main()
