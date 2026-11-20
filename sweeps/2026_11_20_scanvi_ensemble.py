"""Pipeline B (scANVI) and its convex ensemble with pipeline A (logistic regression).

Every cell model is scored on the full pipeline: its out-of-fold probabilities
(temperature-scaled) feed the best bulk model of 2026_11_20_wcls_deconvolution
(own-sample signature, all genes, inverse-variance weights, lambda = 0).

scANVI is transductive: in each fold the held-out patient's cells are the
unlabelled cells, and for the final fit the Kaggle test cells are.

Grid for scANVI: HVGs {2000, 4000} x latent dimensions {10, 30}. For every
scANVI configuration, the ensemble weight of scANVI against the best logistic
regression is chosen from {0, 0.1, ..., 1} on the pooled out-of-fold S.
"""

import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cross_validation import (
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

SEED = 0
LOGREG_CONFIG = LogRegConfig(n_hvg=2000, C=1.0, standardise=True, seed=SEED)
N_HVG = [2000, 4000]
N_LATENT = [10, 30]
ENSEMBLE_WEIGHTS = [round(w, 1) for w in np.linspace(0.0, 1.0, 11)]


def scanvi_label(config: ScanviConfig) -> str:
    return f"scanvi_hvg{config.n_hvg}_lat{config.n_latent}"


def logreg_oof(sweep, sc, folds):
    return out_of_fold_predictions(
        "logreg",
        lambda: LogRegAnnotator(LOGREG_CONFIG),
        asdict(LOGREG_CONFIG),
        sc,
        folds,
        SEED,
        sweep.log.info,
    )


def scanvi_oof(sweep, sc, folds, config: ScanviConfig):
    return out_of_fold_predictions(
        "scanvi", lambda: ScanviAnnotator(config), asdict(config), sc, folds, SEED, sweep.log.info
    )


def record(sweep, label, config_dict, cells, sc, bulk, folds, extra) -> dict:
    metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
    metrics.update(extra)
    run_dir = sweep.run_dir(label)
    np.savez_compressed(
        run_dir / "oof_cells.npz", probs=cells, barcodes=sc.adata.obs_names.to_numpy(str)
    )
    bulk_pred.to_csv(run_dir / "oof_bulk.csv")
    confusion_table(cells, sc.labels()).to_csv(run_dir / "confusion.csv")
    sweep.record(label, config_dict, metrics, fold_scores)
    sweep.log.info(
        f"{label}: S_pooled {metrics['S_pooled']:.4f} (cell {metrics['cell_term_pooled']:.4f}, "
        f"bulk {metrics['bulk_term_pooled']:.4f}), acc {metrics['accuracy_mean']:.4f}"
    )
    return metrics


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    logreg_cells, logreg_temperature = calibrate_out_of_fold(
        logreg_oof(sweep, sc, folds), sc, "none"
    )
    if not sweep.is_done("logreg_only"):
        record(
            sweep,
            "logreg_only",
            {"model": "logreg", "scanvi_weight": 0.0},
            logreg_cells,
            sc,
            bulk,
            folds,
            {"temperature": logreg_temperature},
        )

    for n_hvg, n_latent in itertools.product(N_HVG, N_LATENT):
        config = ScanviConfig(n_hvg=n_hvg, n_latent=n_latent, seed=SEED)
        base = scanvi_label(config)
        labels_needed = [f"{base}_w{w}" for w in ENSEMBLE_WEIGHTS if w > 0]
        if all(sweep.is_done(label) for label in labels_needed):
            continue

        sweep.log.info(f"model {base}")
        scanvi_cells, scanvi_temperature = calibrate_out_of_fold(
            scanvi_oof(sweep, sc, folds, config), sc, "none"
        )
        for weight in ENSEMBLE_WEIGHTS[1:]:
            label = f"{base}_w{weight}"
            if sweep.is_done(label):
                continue
            if weight == 1.0:
                cells, temperature = scanvi_cells, scanvi_temperature
            else:
                cells, temperature = calibrated_blend(
                    [scanvi_cells, logreg_cells], [weight, 1 - weight], labels
                )
            config_dict = {"model": "scanvi+logreg", **asdict(config), "scanvi_weight": weight}
            record(
                sweep,
                label,
                config_dict,
                cells,
                sc,
                bulk,
                folds,
                {"temperature": temperature, "scanvi_temperature": scanvi_temperature},
            )


def fit_final(sweep, sc, bulk, folds, best: dict) -> None:
    """Refit the selected cell model(s) on all training cells and write a test submission."""
    label = best["label"]
    weight = float(best["scanvi_weight"])
    sweep.log.info(f"final fit of {label}")
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    train_prior = class_frequencies(sc.labels())
    labels = sc.labels()

    parts, oof_parts, weights, final_fit = [], [], [], {"label": label, "scanvi_weight": weight}
    if weight < 1.0:
        oof_cells, temperature = calibrate_out_of_fold(logreg_oof(sweep, sc, folds), sc, "none")
        _, raw = fit_and_predict(lambda: LogRegAnnotator(LOGREG_CONFIG), sc, test_sc, SEED)
        parts.append(postprocess_cells(raw, test_sc.samples, temperature, train_prior, "none"))
        oof_parts.append(oof_cells)
        weights.append(1 - weight)
        final_fit["logreg"] = {"config": asdict(LOGREG_CONFIG), "temperature": temperature}
    if weight > 0.0:
        config = ScanviConfig(n_hvg=int(best["n_hvg"]), n_latent=int(best["n_latent"]), seed=SEED)
        oof_cells, temperature = calibrate_out_of_fold(
            scanvi_oof(sweep, sc, folds, config), sc, "none"
        )
        _, raw = fit_and_predict(lambda: ScanviAnnotator(config), sc, test_sc, SEED)
        parts.append(postprocess_cells(raw, test_sc.samples, temperature, train_prior, "none"))
        oof_parts.append(oof_cells)
        weights.append(weight)
        final_fit["scanvi"] = {"config": asdict(config), "temperature": temperature}

    if len(parts) == 1:
        cells = parts[0]
    else:
        blend_temperature = fit_temperature(blend(oof_parts, weights), labels)
        cells = apply_temperature(blend(parts, weights), blend_temperature)
        final_fit["blend_temperature"] = blend_temperature

    bulk_config = BulkModelConfig()
    bulk_pred = deconvolve_test(sc, bulk, test_sc, cells, test_bulk, bulk_config)
    final_fit["bulk"] = {**asdict(bulk_config)}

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
