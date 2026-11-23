"""Derive the test-similarity weights of the training patients and rescore every stored sweep.

1. Each Kaggle test cell votes for the training patients of its 15 nearest
   training cells (codebase/experiments/test_similarity.py). The mean vote
   share per patient is the weight. k = 5 and 50 and 20 / 50 components are
   recorded as a sensitivity check.
2. A row-level check on the submitted pipeline: weighting every out-of-fold
   training cell by how often it is a test cell's neighbour, instead of
   weighting whole folds, shows how much the fold-level approximation loses.
3. Every logs/metrics_scores/<sweep>/<label>_folds.csv is rescored with the
   weights, and the best configuration of each sweep is compared under the
   plain and the weighted score.

Outputs in logs/sweep_outputs/2026_11_23_test_similarity_cv/:
weights.json, votes_by_test_sample.csv, sensitivity.csv, rescored.csv,
best_per_sweep.csv, sweep.log.
"""

import json

import numpy as np
import pandas as pd

from codebase.experiments.cross_validation import class_frequencies, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.metrics import one_hot, row_brier
from codebase.experiments.sweep import Sweep
from codebase.experiments.test_similarity import (
    TEST_SIMILARITY_WEIGHTS,
    nearest_training_cells,
    neighbour_votes,
    patient_weights,
    weighted_pooled_score,
)
from codebase.features.io import load_single_cell
from codebase.paths import METRICS_DIR, SWEEP_OUTPUT_DIR

SUBMITTED_OOF = SWEEP_OUTPUT_DIR / "2026_11_21_scanvi_15_seeds/seeds15_w0.8_beta0.25/oof_cells.npz"
SUBMITTED_FOLDS = METRICS_DIR / "2026_11_21_scanvi_15_seeds/seeds15_w0.8_beta0.25_folds.csv"


def row_level_cell_term(sc, folds, probs, row_weights) -> float:
    labels = sc.labels()
    target = one_hot(labels)
    brier = row_brier(probs, target)
    reference = np.empty(len(labels))
    for fold in folds:
        val = fold.val_cells(sc)
        prior = class_frequencies(labels[~val])
        reference[val] = row_brier(np.tile(prior, (val.sum(), 1)), target[val])
    return float((row_weights * brier).sum() / (row_weights * reference).sum())


def rescore_all(weights: dict[str, float]) -> pd.DataFrame:
    rows = []
    for path in sorted(METRICS_DIR.glob("*/*_folds.csv")):
        folds = pd.read_csv(path, index_col=0)
        if set(folds.index) != set(weights):
            continue
        plain = summarise_folds(folds)
        weighted = weighted_pooled_score(folds, weights)
        rows.append(
            {
                "sweep": path.parent.name,
                "label": path.name.removesuffix("_folds.csv"),
                "S_pooled": plain["S_pooled"],
                "cell_term_pooled": plain["cell_term_pooled"],
                "bulk_term_pooled": plain["bulk_term_pooled"],
                **weighted,
            }
        )
    return pd.DataFrame(rows)


def best_per_sweep(rescored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sweep, table in rescored.groupby("sweep"):
        plain_best = table.loc[table["S_pooled"].idxmin()]
        weighted_best = table.loc[table["S_weighted"].idxmin()]
        rows.append(
            {
                "sweep": sweep,
                "n_configs": len(table),
                "best_plain": plain_best["label"],
                "best_weighted": weighted_best["label"],
                "same": plain_best["label"] == weighted_best["label"],
                "S_weighted_of_best_plain": plain_best["S_weighted"],
                "S_weighted_of_best_weighted": weighted_best["S_weighted"],
                "spearman_plain_vs_weighted": table["S_pooled"].corr(
                    table["S_weighted"], method="spearman"
                ),
            }
        )
    return pd.DataFrame(rows)


def main():
    sweep = Sweep("2026_11_23_test_similarity_cv")
    log = sweep.log.info
    sc, test = load_single_cell("train"), load_single_cell("test")

    votes = neighbour_votes(sc, test)
    weights = patient_weights(votes)
    log(f"weights (k 15, 30 PCs): {json.dumps({p: round(w, 4) for p, w in weights.items()})}")
    if not np.allclose(list(weights.values()), list(TEST_SIMILARITY_WEIGHTS.values()), atol=1e-6):
        log("weights differ from TEST_SIMILARITY_WEIGHTS")
    (sweep.output_dir / "weights.json").write_text(
        json.dumps(
            {
                "weights": weights,
                "n_hvg": 2000,
                "n_components": 30,
                "n_neighbours": 15,
                "seed": 0,
                "train_cell_share": {
                    p: float((sc.patients == p).mean()) for p in sorted(set(sc.patients))
                },
            },
            indent=2,
        )
    )
    by_sample = votes.groupby(test.samples).mean()
    by_sample.to_csv(sweep.output_dir / "votes_by_test_sample.csv")
    log(f"votes by test sample:\n{by_sample.round(3).to_string()}")

    sensitivity = {}
    for n_neighbours, n_components in [(5, 30), (50, 30), (15, 20), (15, 50)]:
        alternative = neighbour_votes(
            sc, test, n_components=n_components, n_neighbours=n_neighbours
        )
        sensitivity[f"k{n_neighbours}_pc{n_components}"] = patient_weights(alternative)
    sensitivity["k15_pc30"] = weights
    sensitivity = pd.DataFrame(sensitivity).T
    sensitivity.to_csv(sweep.output_dir / "sensitivity.csv")
    log(f"weight sensitivity:\n{sensitivity.round(4).to_string()}")

    folds = leave_one_patient_out(sc)
    submitted_folds = pd.read_csv(SUBMITTED_FOLDS, index_col=0)
    with np.load(SUBMITTED_OOF) as stored:
        submitted_probs = stored["probs"]
    neighbours = nearest_training_cells(sc, test)
    counts = np.bincount(neighbours.ravel(), minlength=sc.adata.n_obs).astype(float)
    uniform = row_level_cell_term(sc, folds, submitted_probs, np.ones(len(counts)))
    row_level = row_level_cell_term(sc, folds, submitted_probs, counts)
    fold_level = weighted_pooled_score(submitted_folds, weights)
    log(
        f"submitted pipeline cell term: plain {uniform:.5f} "
        f"(stored {summarise_folds(submitted_folds)['cell_term_pooled']:.5f}), "
        f"fold-level weighted {fold_level['cell_term_weighted']:.5f}, "
        f"row-level weighted {row_level:.5f}"
    )

    rescored = rescore_all(weights)
    for name, alternative in sensitivity.iterrows():
        rescored[f"S_weighted_{name}"] = [
            weighted_pooled_score(
                pd.read_csv(METRICS_DIR / s / f"{label}_folds.csv", index_col=0),
                alternative.to_dict(),
            )["S_weighted"]
            for s, label in zip(rescored["sweep"], rescored["label"])
        ]
    rescored.to_csv(sweep.output_dir / "rescored.csv", index=False)
    best = best_per_sweep(rescored)
    best.to_csv(sweep.output_dir / "best_per_sweep.csv", index=False)
    log(f"best per sweep:\n{best.to_string()}")


if __name__ == "__main__":
    main()
