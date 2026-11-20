"""Seed averaging of scANVI, blended with logistic regression and scored end to end.

scANVI results vary with its settings and its random initialisation (one run
collapsed on P7 in 2026_11_20_scanvi_ensemble), so we average the raw
out-of-fold probabilities of the same configuration trained with seeds
0..N_SEEDS-1. For every number of seeds n = 1..N_SEEDS the average of the
first n seeds is temperature-scaled and blended with the logistic regression
(scANVI weight on a 0.1 grid), then scored with the best W-CLS bulk model.
"""

import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cross_validation import (
    OutOfFold,
    calibrate_out_of_fold,
    class_frequencies,
    fit_and_predict,
    out_of_fold_predictions,
    postprocess_cells,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.metrics import confusion_table
from codebase.experiments.pipeline import (
    BulkModelConfig,
    blend,
    calibrated_blend,
    deconvolve_test,
    score_pipeline,
)
from codebase.experiments.submission import write_submission
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator, LogRegConfig
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig

LOGREG_CONFIG = LogRegConfig(n_hvg=2000, C=1.0, standardise=True, seed=0)
SCANVI_CONFIG = ScanviConfig(n_hvg=2000, n_latent=30, seed=0)
N_SEEDS = 5
ENSEMBLE_WEIGHTS = [round(w, 1) for w in np.linspace(0.1, 1.0, 10)]


def scanvi_seed_oof(sweep, sc, folds, seed: int) -> OutOfFold:
    config = replace(SCANVI_CONFIG, seed=seed)
    return out_of_fold_predictions(
        "scanvi", lambda: ScanviAnnotator(config), asdict(config), sc, folds, seed, sweep.log.info
    )


def averaged(oofs: list[OutOfFold]) -> OutOfFold:
    first = oofs[0]
    return OutOfFold(np.mean([o.probs for o in oofs], axis=0), first.fold, first.train_priors)


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    logreg = out_of_fold_predictions(
        "logreg", lambda: LogRegAnnotator(LOGREG_CONFIG), asdict(LOGREG_CONFIG), sc, folds, 0
    )
    logreg_cells, _ = calibrate_out_of_fold(logreg, sc, "none")

    seed_oofs = []
    for seed in range(N_SEEDS):
        sweep.log.info(f"scANVI seed {seed}")
        seed_oofs.append(scanvi_seed_oof(sweep, sc, folds, seed))
        accuracy = (seed_oofs[-1].probs.argmax(axis=1) == labels).mean()
        sweep.log.info(f"  seed {seed}: pooled raw accuracy {accuracy:.4f}")

    for n_seeds in range(1, N_SEEDS + 1):
        scanvi_cells, _ = calibrate_out_of_fold(averaged(seed_oofs[:n_seeds]), sc, "none")
        for weight in ENSEMBLE_WEIGHTS:
            label = f"seeds{n_seeds}_w{weight}"
            if sweep.is_done(label):
                continue
            if weight == 1.0:
                cells, temperature = scanvi_cells, None
            else:
                cells, temperature = calibrated_blend(
                    [scanvi_cells, logreg_cells], [weight, 1 - weight], labels
                )
            metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
            metrics["temperature"] = temperature
            config = {"n_seeds": n_seeds, "scanvi_weight": weight, **asdict(SCANVI_CONFIG)}
            sweep.record(label, config, metrics, fold_scores)
            run_dir = sweep.run_dir(label)
            np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
            bulk_pred.to_csv(run_dir / "oof_bulk.csv")
            confusion_table(cells, labels).to_csv(run_dir / "confusion.csv")
            sweep.log.info(
                f"{label}: S_pooled {metrics['S_pooled']:.4f} "
                f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f})"
            )

    for seed, oof in enumerate(seed_oofs):
        cells, _ = calibrate_out_of_fold(oof, sc, "none")
        metrics, _, _ = score_pipeline(sc, bulk, folds, cells)
        sweep.log.info(f"single seed {seed} alone: S_pooled {metrics['S_pooled']:.4f}")


def fit_final(sweep, sc, bulk, folds, best: dict) -> None:
    n_seeds, weight = int(best["n_seeds"]), float(best["scanvi_weight"])
    label = f"seeds{n_seeds}_w{weight}"
    sweep.log.info(f"final fit of {label}")
    labels = sc.labels()
    train_prior = class_frequencies(labels)
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")

    seed_oofs = [scanvi_seed_oof(sweep, sc, folds, seed) for seed in range(n_seeds)]
    scanvi_oof_cells, scanvi_temperature = calibrate_out_of_fold(averaged(seed_oofs), sc, "none")
    raw_test = []
    for seed in range(n_seeds):
        config = replace(SCANVI_CONFIG, seed=seed)
        _, raw = fit_and_predict(partial(ScanviAnnotator, config), sc, test_sc, seed)
        raw_test.append(raw)
    scanvi_test = postprocess_cells(
        np.mean(raw_test, axis=0), test_sc.samples, scanvi_temperature, train_prior, "none"
    )
    final_fit = {
        "scanvi": {
            "config": asdict(SCANVI_CONFIG),
            "n_seeds": n_seeds,
            "temperature": scanvi_temperature,
        },
        "scanvi_weight": weight,
    }

    if weight < 1.0:
        logreg = out_of_fold_predictions(
            "logreg", lambda: LogRegAnnotator(LOGREG_CONFIG), asdict(LOGREG_CONFIG), sc, folds, 0
        )
        logreg_oof_cells, logreg_temperature = calibrate_out_of_fold(logreg, sc, "none")
        _, raw = fit_and_predict(lambda: LogRegAnnotator(LOGREG_CONFIG), sc, test_sc, 0)
        logreg_test = postprocess_cells(
            raw, test_sc.samples, logreg_temperature, train_prior, "none"
        )
        weights = [weight, 1 - weight]
        blend_temperature = fit_temperature(
            blend([scanvi_oof_cells, logreg_oof_cells], weights), labels
        )
        cells = apply_temperature(blend([scanvi_test, logreg_test], weights), blend_temperature)
        final_fit["logreg"] = {"config": asdict(LOGREG_CONFIG), "temperature": logreg_temperature}
        final_fit["blend_temperature"] = blend_temperature
    else:
        cells = scanvi_test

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
