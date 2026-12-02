"""Collect the small tables that project_walkthrough.py shows into notebooks/walkthrough_data/.

The sweeps write their results to logs/, which is not part of the repository.
This script copies the summaries, per-fold scores, confusion matrices and
diagnostics the walkthrough needs, so that the notebook runs from the
repository alone. Only aggregates are exported, no competition data.
"""

import json
import shutil

import numpy as np
import pandas as pd

from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.paths import METRICS_DIR, PREDICTION_CACHE_DIR, REPO_ROOT, SWEEP_OUTPUT_DIR

OUT = REPO_ROOT / "notebooks" / "walkthrough_data"
SWEEPS = [
    "2026_11_20_logreg_prior_baseline",
    "2026_11_20_wcls_deconvolution",
    "2026_11_20_scanvi_ensemble",
    "2026_11_20_blend_smoothing",
    "2026_11_20_scanvi_seeds",
    "2026_11_20_signature_sharpness",
    "2026_11_20_group_specialist",
    "2026_11_21_scanvi_test_pool",
    "2026_11_21_simulated_residual",
    "2026_11_21_scanvi_15_seeds",
    "2026_11_23_specialist_genes",
]
# nested configurations that are spelled out in the label and other columns already
NESTED_COLUMNS = ["logreg", "scanvi", "bulk", "simulation", "correction"]
FOLD_COLUMNS = ["S", "cell_term", "bulk_term", "accuracy", "macro_f1"]
CONFUSIONS = {
    "baseline": "2026_11_20_logreg_prior_baseline/hvg2000_C1.0_std1_emnone",
    "scanvi_blend": "2026_11_20_scanvi_ensemble/scanvi_hvg2000_lat30_w0.6",
    "submitted": "2026_11_21_scanvi_15_seeds/seeds15_w0.8_beta0.25",
}
COMPARISONS = {
    "acceptance_test_pool.json": "2026_11_21_scanvi_test_pool/pool_comparison.json",
    "acceptance_simulated_residual.json": "2026_11_21_simulated_residual/comparison.json",
    "acceptance_15_seeds.json": "2026_11_21_scanvi_15_seeds/comparison.json",
    "protocol_comparison.json": "2026_11_21_final_fit_protocols/protocol_comparison.json",
    "acceptance_specialist_genes.json": "2026_11_23_specialist_genes/comparison.json",
}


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


def export_seed_accuracies(sc) -> None:
    """Raw accuracy of every cached scANVI seed of the submitted configuration, per fold."""
    labels, fold_of = sc.labels(), sc.patients  # one leave-one-patient-out fold per patient
    rows = []
    for entry in sorted((PREDICTION_CACHE_DIR / "scanvi").iterdir()):
        config = json.loads((entry / "config.json").read_text())["config"]
        if (config["n_hvg"], config["n_latent"]) != (2000, 30):
            continue
        with np.load(entry / "oof.npz") as stored:
            correct = stored["probs"].argmax(axis=1) == labels
        for fold in sorted(set(fold_of)):
            rows.append(
                {
                    "seed": config["seed"],
                    "unlabelled_pool": config["unlabelled_pool"],
                    "fold": fold,
                    "accuracy": correct[fold_of == fold].mean(),
                }
            )
    pd.DataFrame(rows).sort_values(["unlabelled_pool", "seed", "fold"]).to_csv(
        OUT / "scanvi_seed_accuracy.csv", index=False
    )


def export_compositions(sc, test_sc) -> None:
    train = pd.crosstab(sc.samples, sc.adata.obs["cell_type"].astype(str).to_numpy())
    train = train.reindex(columns=CELL_TYPES, fill_value=0)
    train.insert(0, "patient", pd.Series(sc.patients, index=sc.samples).groupby(level=0).first())
    train.rename_axis("sample").to_csv(OUT / "train_cell_counts.csv")

    with np.load(SWEEP_OUTPUT_DIR / CONFUSIONS["submitted"] / "oof_cells.npz") as stored:
        oof = pd.DataFrame(stored["probs"], columns=CELL_TYPES).groupby(sc.samples).mean()
    oof.rename_axis("sample").to_csv(OUT / "train_predicted_composition.csv")

    submitted = "2026_11_21_final_fit_protocols/seeds15_w0.8_beta0.25_per_patient"
    with np.load(SWEEP_OUTPUT_DIR / submitted / "test_cells.npz") as stored:
        probs = stored["probs"]
    composition = pd.DataFrame(probs, columns=CELL_TYPES).groupby(test_sc.samples).mean()
    composition.insert(0, "n_cells", pd.Series(test_sc.samples).value_counts())
    composition.rename_axis("sample").to_csv(OUT / "test_predicted_composition.csv")


def export_bulk_errors(sc) -> None:
    """Squared error per training bulk and cell type of the submitted pipeline, out of fold."""
    bulk = load_bulk("train")
    predicted = pd.read_csv(
        SWEEP_OUTPUT_DIR / CONFUSIONS["submitted"] / "oof_bulk.csv", index_col=0
    )
    errors = (predicted[CELL_TYPES] - bulk.proportions.loc[predicted.index]) ** 2
    errors.insert(0, "sample", bulk.metadata.loc[errors.index, "sample"])
    errors.rename_axis("bulk").to_csv(OUT / "submitted_bulk_squared_errors.csv")


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "sweeps").mkdir(parents=True)
    (OUT / "folds").mkdir()
    (OUT / "confusion").mkdir()

    export_sweeps()
    for name, run in CONFUSIONS.items():
        shutil.copy(SWEEP_OUTPUT_DIR / run / "confusion.csv", OUT / "confusion" / f"{name}.csv")
    for name, source in COMPARISONS.items():
        shutil.copy(SWEEP_OUTPUT_DIR / source, OUT / name)

    sc, test_sc = load_single_cell("train"), load_single_cell("test")
    export_seed_accuracies(sc)
    export_compositions(sc, test_sc)
    export_bulk_errors(sc)


if __name__ == "__main__":
    main()
