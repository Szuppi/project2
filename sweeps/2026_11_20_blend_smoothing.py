"""Blend of pipelines A, B and C followed by neighbourhood smoothing, scored end to end.

Components (out-of-fold probabilities, each temperature-scaled on its own):
logistic regression (A), scANVI (B) and the kNN label transfer in the Harmony
embedding (C). They are combined with convex weights on a 0.1 grid of the
simplex, the blend is smoothed over each cell's k nearest held-out neighbours
in the Harmony embedding with strength alpha, and a final temperature is
fit on the pooled out-of-fold predictions.

Search in two stages, because the bulk model is the expensive part:
1. every (weights, k, alpha) is scored on the pooled cell term only;
2. the best TOP_N of these are scored on the full pipeline (cells + own-sample
   W-CLS deconvolution) and ranked by S_pooled.
"""

import itertools
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cross_validation import (
    calibrate_out_of_fold,
    class_frequencies,
    fit_and_predict,
    out_of_fold_predictions,
    postprocess_cells,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.metrics import confusion_table, one_hot, row_brier
from codebase.experiments.pipeline import BulkModelConfig, blend, deconvolve_test, score_pipeline
from codebase.experiments.submission import write_submission
from codebase.experiments.sweep import Sweep
from codebase.features.embedding import harmony_embedding
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator, LogRegConfig
from codebase.models.annotation.neighbours import KnnAnnotator, KnnConfig, smooth_over_neighbours
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig

SEED = 0
COMPONENTS = {
    "logreg": (LogRegAnnotator, LogRegConfig(n_hvg=2000, C=1.0, standardise=True, seed=SEED)),
    "scanvi": (ScanviAnnotator, ScanviConfig(n_hvg=2000, n_latent=30, seed=SEED)),
    "knn": (KnnAnnotator, KnnConfig(n_neighbours=30, seed=SEED)),
}
WEIGHT_GRID = [
    tuple(float(x) for x in w)
    for w in itertools.product(np.round(np.linspace(0, 1, 11), 1), repeat=3)
    if np.isclose(sum(w), 1)
]
SMOOTHING = [(0, 0.0)] + list(itertools.product([5, 10, 20], [0.25, 0.5, 0.75]))
TOP_N = 25


def label_of(weights, n_neighbours, alpha) -> str:
    w = "_".join(f"{name}{weight:g}" for name, weight in zip(COMPONENTS, weights))
    return f"{w}_smooth_k{n_neighbours}_a{alpha:g}"


def component_oofs(sweep, sc, folds) -> dict[str, np.ndarray]:
    calibrated = {}
    for name, (model_class, config) in COMPONENTS.items():
        oof = out_of_fold_predictions(
            name, partial(model_class, config), asdict(config), sc, folds, SEED, sweep.log.info
        )
        calibrated[name], _ = calibrate_out_of_fold(oof, sc, "none")
    return calibrated


def fold_embeddings(sc, folds) -> list[tuple[np.ndarray, np.ndarray]]:
    """(mask of held-out cells, Harmony embedding of those cells) per fold."""
    embeddings = []
    for fold in folds:
        val = fold.val_cells(sc)
        _, target_embedding = harmony_embedding(sc.subset(~val), sc.subset(val), seed=SEED)
        embeddings.append((val, target_embedding))
    return embeddings


def smooth_and_calibrate(blended, embeddings, n_neighbours, alpha, labels):
    smoothed = blended.copy()
    if alpha > 0:
        for val, embedding in embeddings:
            smoothed[val] = smooth_over_neighbours(blended[val], embedding, n_neighbours, alpha)
    temperature = fit_temperature(smoothed, labels)
    return apply_temperature(smoothed, temperature), temperature


def cell_term_pooled(cells, sc, folds) -> float:
    labels = sc.labels()
    total, reference = 0.0, 0.0
    for fold in folds:
        val = fold.val_cells(sc)
        target = one_hot(labels[val])
        frequencies = class_frequencies(labels[~val])
        total += row_brier(cells[val], target).sum()
        reference += row_brier(np.tile(frequencies, (val.sum(), 1)), target).sum()
    return total / reference


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    components = component_oofs(sweep, sc, folds)
    embeddings = fold_embeddings(sc, folds)

    stage_one = []
    for weights, (n_neighbours, alpha) in itertools.product(WEIGHT_GRID, SMOOTHING):
        blended = blend([components[name] for name in COMPONENTS], list(weights))
        cells, _ = smooth_and_calibrate(blended, embeddings, n_neighbours, alpha, labels)
        stage_one.append((cell_term_pooled(cells, sc, folds), weights, n_neighbours, alpha))
    stage_one.sort(key=lambda row: row[0])
    table = pd.DataFrame(stage_one, columns=["cell_term_pooled", "weights", "k", "alpha"])
    table.to_csv(sweep.metrics_dir / "stage_one_cell_terms.csv", index=False)
    sweep.log.info("stage one, best cell terms:\n" + table.head(10).to_string())

    for _, weights, n_neighbours, alpha in stage_one[:TOP_N]:
        label = label_of(weights, n_neighbours, alpha)
        if sweep.is_done(label):
            continue
        blended = blend([components[name] for name in COMPONENTS], list(weights))
        cells, temperature = smooth_and_calibrate(blended, embeddings, n_neighbours, alpha, labels)
        metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
        metrics["temperature"] = temperature
        config = {
            **{f"weight_{name}": float(w) for name, w in zip(COMPONENTS, weights)},
            "smooth_k": n_neighbours,
            "smooth_alpha": alpha,
        }
        sweep.record(label, config, metrics, fold_scores)
        run_dir = sweep.run_dir(label)
        np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
        bulk_pred.to_csv(run_dir / "oof_bulk.csv")
        confusion_table(cells, labels).to_csv(run_dir / "confusion.csv")
        sweep.log.info(
            f"{label}: S_pooled {metrics['S_pooled']:.4f} (cell {metrics['cell_term_pooled']:.4f}, "
            f"bulk {metrics['bulk_term_pooled']:.4f}), acc {metrics['accuracy_mean']:.4f}"
        )


def fit_final(sweep, sc, bulk, folds, best: dict) -> None:
    weights = [best[f"weight_{name}"] for name in COMPONENTS]
    n_neighbours, alpha = int(best["smooth_k"]), float(best["smooth_alpha"])
    label = label_of(weights, n_neighbours, alpha)
    sweep.log.info(f"final fit of {label}")
    labels = sc.labels()
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    train_prior = class_frequencies(labels)

    oof_parts, test_parts, final_fit = [], [], {"label": label, "components": {}}
    for (name, (model_class, config)), weight in zip(COMPONENTS.items(), weights):
        oof = out_of_fold_predictions(
            name, partial(model_class, config), asdict(config), sc, folds, SEED, sweep.log.info
        )
        oof_cells, temperature = calibrate_out_of_fold(oof, sc, "none")
        oof_parts.append(oof_cells)
        if weight > 0:
            _, raw = fit_and_predict(partial(model_class, config), sc, test_sc, SEED)
            test_parts.append(
                postprocess_cells(raw, test_sc.samples, temperature, train_prior, "none")
            )
        else:
            test_parts.append(np.zeros((test_sc.adata.n_obs, oof_cells.shape[1])))
        final_fit["components"][name] = {
            "config": asdict(config),
            "weight": weight,
            "temperature": temperature,
        }

    _, final_temperature = smooth_and_calibrate(
        blend(oof_parts, weights), fold_embeddings(sc, folds), n_neighbours, alpha, labels
    )
    test_blend = blend(test_parts, weights)
    if alpha > 0:
        _, test_embedding = harmony_embedding(sc, test_sc, seed=SEED)
        test_blend = smooth_over_neighbours(test_blend, test_embedding, n_neighbours, alpha)
    cells = apply_temperature(test_blend, final_temperature)
    final_fit.update(
        {"smooth_k": n_neighbours, "smooth_alpha": alpha, "temperature": final_temperature}
    )

    bulk_config = BulkModelConfig()
    bulk_pred = deconvolve_test(sc, bulk, test_sc, cells, test_bulk, bulk_config)
    final_fit["bulk"] = asdict(bulk_config)

    run_dir = sweep.run_dir(label)
    (run_dir / "final_fit.json").write_text(json.dumps(final_fit, indent=2, default=str))
    np.savez_compressed(run_dir / "test_cells.npz", probs=cells)
    write_submission(
        test_sc.adata.obs_names.tolist(),
        cells,
        test_bulk.metadata.index.tolist(),
        bulk_pred.to_numpy(),
        run_dir / "submission.csv",
    )
    sweep.log.info(f"submission written to {run_dir / 'submission.csv'}")


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    evaluate(sweep, sc, bulk, folds)

    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_mean", "S_std"]
    sweep.log.info("top configurations:\n" + summary.head(15)[columns].to_string())
    fit_final(sweep, sc, bulk, folds, summary.iloc[0].to_dict())


if __name__ == "__main__":
    main()
