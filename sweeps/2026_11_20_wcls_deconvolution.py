"""Pipeline 2: prior-regularised W-CLS deconvolution on top of the baseline cell annotation.

The cell predictions are fixed to the best configuration of
2026_11_20_logreg_prior_baseline (2000 HVGs, C = 1, standardised, no EM
prior shift). Their out-of-fold probabilities give, for every held-out bulk
sample, the prior p0 and (for own-sample signatures) the soft cell-type
weights of its single-cell sample.

Grid: signature source {pooled, own_sample} x markers per type
{10, 25, 50, 100, 200, all} x exclusivity {overlapping, fold change >= 2,
fold change >= 4} x gene weighting {none, poisson, inverse_variance} x lambda.
"""

import itertools
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from codebase.experiments.cross_validation import (
    calibrate_out_of_fold,
    class_frequencies,
    fit_and_predict,
    out_of_fold_predictions,
    postprocess_cells,
    score_folds,
    summarise_folds,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.submission import write_submission
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator, LogRegConfig
from codebase.models.deconvolution.wcls import (
    SIGNATURE_SOURCES,
    WEIGHTINGS,
    SignatureDeconvolver,
    WCLSConfig,
)

SEED = 0
CELL_CONFIG = LogRegConfig(n_hvg=2000, C=1.0, standardise=True, seed=SEED)
CELL_PRIOR_SHIFT = "none"

N_MARKERS = [10, 25, 50, 100, 200]
FOLD_CHANGES = [None, 2.0, 4.0]
MARKER_SETS = [(None, None)] + list(itertools.product(N_MARKERS, FOLD_CHANGES))
LAMBDAS = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]
WEIGHT_LABELS = {"none": "none", "poisson": "pois", "inverse_variance": "ivar"}
SOURCE_LABELS = {"pooled": "pooled", "own_sample": "own"}


def label_of(source: str, n_markers, fold_change, config: WCLSConfig) -> str:
    markers = "all" if n_markers is None else n_markers
    exclusivity = "none" if fold_change is None else f"{fold_change:g}"
    return (
        f"sig{SOURCE_LABELS[source]}_k{markers}_fc{exclusivity}"
        f"_w{WEIGHT_LABELS[config.weighting]}_lam{config.lam:g}"
    )


def cell_predictions(sweep, sc, folds):
    oof = out_of_fold_predictions(
        "logreg",
        lambda: LogRegAnnotator(CELL_CONFIG),
        asdict(CELL_CONFIG),
        sc,
        folds,
        SEED,
        sweep.log.info,
    )
    return calibrate_out_of_fold(oof, sc, CELL_PRIOR_SHIFT)


def fit_fold_deconvolvers(sc, bulk, folds, cells):
    """Fitted deconvolver and prepared held-out bulks for every (fold, signature source)."""
    fitted = {}
    for fold, source in itertools.product(folds, SIGNATURE_SOURCES):
        val = fold.val_cells(sc)
        deconvolver = SignatureDeconvolver(source).fit(
            sc.subset(~val), bulk.subset(fold.train_bulk_ids(bulk))
        )
        prepared = deconvolver.prepare(
            sc.subset(val), cells[val], bulk.subset(fold.val_bulk_ids(bulk))
        )
        fitted[fold.name, source] = (deconvolver, prepared)
    return fitted


def evaluate(sweep, sc, bulk, folds, cells, fitted) -> None:
    grid = itertools.product(SIGNATURE_SOURCES, MARKER_SETS, WEIGHTINGS, LAMBDAS)
    for source, (n_markers, fold_change), weighting, lam in grid:
        config = WCLSConfig(lam=lam, weighting=weighting)
        label = label_of(source, n_markers, fold_change, config)
        if sweep.is_done(label):
            continue

        predictions, conditions, n_genes = [], [], []
        for fold in folds:
            deconvolver, prepared = fitted[fold.name, source]
            predictions.append(deconvolver.predict(prepared, n_markers, fold_change, config))
            conditions.append(deconvolver.condition_number(n_markers, fold_change))
            n_genes.append(len(deconvolver.selected_genes(n_markers, fold_change)))
        bulk_pred = pd.concat(predictions)

        fold_scores = score_folds(cells, bulk_pred, sc, bulk, folds)
        metrics = summarise_folds(fold_scores)
        weights = fold_scores["n_bulk"]
        metrics["bulk_brier_mean"] = float(
            (fold_scores["bulk_brier"] * weights).sum() / weights.sum()
        )
        metrics["condition_number_mean"] = float(np.mean(conditions))
        metrics["n_genes_mean"] = float(np.mean(n_genes))

        config_dict = {
            "signature_source": source,
            "n_markers": n_markers,
            "fold_change": fold_change,
            **asdict(config),
        }
        sweep.record(label, config_dict, metrics, fold_scores)
        bulk_pred.to_csv(sweep.run_dir(label) / "oof_bulk.csv")
        sweep.log.info(
            f"{label}: S_pooled {metrics['S_pooled']:.4f}, "
            f"bulk term {metrics['bulk_term_pooled']:.4f}, "
            f"bulk Brier {metrics['bulk_brier_mean']:.4f}, "
            f"cond {metrics['condition_number_mean']:.1f}"
        )


def fit_final(sweep, sc, bulk, folds, best: dict) -> None:
    """Refit cells and deconvolution on all training data and write a test submission."""
    source = best["signature_source"]
    n_markers = None if pd.isna(best["n_markers"]) else int(best["n_markers"])
    fold_change = None if pd.isna(best["fold_change"]) else float(best["fold_change"])
    config = WCLSConfig(lam=float(best["lam"]), weighting=best["weighting"])
    label = label_of(source, n_markers, fold_change, config)
    sweep.log.info(f"final fit of {label}")

    _, temperature = cell_predictions(sweep, sc, folds)
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    cell_model, raw = fit_and_predict(lambda: LogRegAnnotator(CELL_CONFIG), sc, test_sc, SEED)
    train_prior = class_frequencies(sc.labels())
    cells = postprocess_cells(raw, test_sc.samples, temperature, train_prior, CELL_PRIOR_SHIFT)

    deconvolver = SignatureDeconvolver(source).fit(sc, bulk)
    prepared = deconvolver.prepare(test_sc, cells, test_bulk)
    bulk_pred = deconvolver.predict(prepared, n_markers, fold_change, config)

    run_dir = sweep.run_dir(label)
    joblib.dump(
        {"cell_model": cell_model, "deconvolver": deconvolver}, run_dir / "final_model.joblib"
    )
    final_fit = {
        "cell_config": asdict(CELL_CONFIG),
        "cell_prior_shift": CELL_PRIOR_SHIFT,
        "temperature": temperature,
        "deconvolution": {
            "signature_source": source,
            "n_markers": n_markers,
            "fold_change": fold_change,
            **asdict(config),
        },
    }
    (run_dir / "final_fit.json").write_text(json.dumps(final_fit, indent=2))
    write_submission(
        test_sc.adata.obs_names.tolist(),
        cells,
        test_bulk.metadata.index.tolist(),
        bulk_pred.loc[test_bulk.metadata.index].to_numpy(),
        run_dir / "submission.csv",
    )
    sweep.log.info(f"submission written to {run_dir / 'submission.csv'}")


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)

    cells, _ = cell_predictions(sweep, sc, folds)
    fitted = fit_fold_deconvolvers(sc, bulk, folds, cells)
    evaluate(sweep, sc, bulk, folds, cells, fitted)

    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "bulk_brier_mean"]
    sweep.log.info("top configurations:\n" + summary.head(15)[columns].to_string())
    fit_final(sweep, sc, bulk, folds, summary.iloc[0].to_dict())


if __name__ == "__main__":
    main()
