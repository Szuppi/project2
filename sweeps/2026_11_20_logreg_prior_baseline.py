"""Pipeline A (logistic regression) with prior-only bulk deconvolution (pipeline 1).

Grid: number of HVGs x inverse regularisation C x gene standardisation x EM
prior adaptation (none, after temperature scaling, or before it). Temperature
scaling is always applied, fit on the pooled out-of-fold predictions; as a
check on its optimism we also report the score with a temperature fit on the
other four folds only.

Configurations are ranked by the pooled score S_pooled. The best one is refit
on all training cells and used to write a submission file for the Kaggle test
set.
"""

import itertools
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np

from codebase.experiments.cross_validation import (
    PRIOR_SHIFT_MODES,
    calibrate_out_of_fold,
    class_frequencies,
    fit_and_predict,
    out_of_fold_predictions,
    postprocess_cells,
    score_folds,
    summarise_folds,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.metrics import confusion_table
from codebase.experiments.submission import write_submission
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator, LogRegConfig
from codebase.models.deconvolution.prior import composition_prior

SEED = 0
N_HVG = [1000, 2000, 4000, None]
C_VALUES = [0.01, 0.05, 0.2, 1.0]
STANDARDISE = [True, False]
PRIOR_SHIFT_LABELS = {"none": "none", "after_temperature": "after", "before_temperature": "before"}


def label_of(config: LogRegConfig, prior_shift: str) -> str:
    hvg = "all" if config.n_hvg is None else config.n_hvg
    return f"hvg{hvg}_C{config.C}_std{int(config.standardise)}_em{PRIOR_SHIFT_LABELS[prior_shift]}"


def model_oof(sweep, sc, folds, config: LogRegConfig):
    return out_of_fold_predictions(
        "logreg", lambda: LogRegAnnotator(config), asdict(config), sc, folds, SEED, sweep.log.info
    )


def evaluate(sweep, sc, bulk, folds, config: LogRegConfig) -> None:
    pending = [mode for mode in PRIOR_SHIFT_MODES if not sweep.is_done(label_of(config, mode))]
    if not pending:
        return

    sweep.log.info(f"model {label_of(config, 'none').removesuffix('_emnone')}")
    oof = model_oof(sweep, sc, folds, config)

    for prior_shift in pending:
        label = label_of(config, prior_shift)
        cells, temperature = calibrate_out_of_fold(oof, sc, prior_shift)
        bulk_pred = composition_prior(cells, sc.samples, bulk.metadata)
        fold_scores = score_folds(cells, bulk_pred, sc, bulk, folds)
        metrics = summarise_folds(fold_scores)
        metrics["temperature"] = temperature

        cells_cf, _ = calibrate_out_of_fold(oof, sc, prior_shift, cross_fit=True)
        bulk_cf = composition_prior(cells_cf, sc.samples, bulk.metadata)
        crossfit = summarise_folds(score_folds(cells_cf, bulk_cf, sc, bulk, folds))
        metrics["S_pooled_crossfit_temperature"] = crossfit["S_pooled"]

        run_dir = sweep.run_dir(label)
        np.savez_compressed(
            run_dir / "oof_cells.npz", probs=cells, barcodes=sc.adata.obs_names.to_numpy(str)
        )
        bulk_pred.to_csv(run_dir / "oof_bulk.csv")
        confusion_table(cells, sc.labels()).to_csv(run_dir / "confusion.csv")

        sweep.record(label, {**asdict(config), "prior_shift": prior_shift}, metrics, fold_scores)
        sweep.log.info(
            f"  {label}: S_pooled {metrics['S_pooled']:.4f} "
            f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f}), "
            f"fold S {metrics['S_mean']:.4f} +- {metrics['S_std']:.4f}, "
            f"acc {metrics['accuracy_mean']:.4f}, T {temperature:.3f}"
        )


def fit_final(sweep, sc, folds, best: dict) -> None:
    """Refit the best configuration on all training cells and write a test submission."""
    config = LogRegConfig(**{key: best[key] for key in asdict(LogRegConfig())})
    prior_shift = best["prior_shift"]
    label = label_of(config, prior_shift)
    sweep.log.info(f"final fit of {label}")

    _, temperature = calibrate_out_of_fold(model_oof(sweep, sc, folds, config), sc, prior_shift)

    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    model, raw = fit_and_predict(lambda: LogRegAnnotator(config), sc, test_sc, SEED)
    train_prior = class_frequencies(sc.labels())
    cells = postprocess_cells(raw, test_sc.samples, temperature, train_prior, prior_shift)
    bulk_pred = composition_prior(cells, test_sc.samples, test_bulk.metadata)

    run_dir = sweep.run_dir(label)
    joblib.dump(model, run_dir / "final_model.joblib")
    final_fit = {"config": asdict(config), "prior_shift": prior_shift, "temperature": temperature}
    (run_dir / "final_fit.json").write_text(json.dumps(final_fit, indent=2))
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

    for n_hvg, C, standardise in itertools.product(N_HVG, C_VALUES, STANDARDISE):
        config = LogRegConfig(n_hvg=n_hvg, C=C, standardise=standardise, seed=SEED)
        evaluate(sweep, sc, bulk, folds, config)

    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_mean", "S_std"]
    sweep.log.info("top configurations:\n" + summary.head(10)[columns].to_string())

    best = summary.iloc[0].to_dict()
    best["n_hvg"] = None if np.isnan(best["n_hvg"]) else int(best["n_hvg"])
    fit_final(sweep, sc, folds, best)


if __name__ == "__main__":
    main()
