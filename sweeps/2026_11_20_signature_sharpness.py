"""How sharp should the cell weights of the own-sample signature be?

The own-sample signature of a bulk sample averages the counts of the cells in
its single-cell sample, each cell weighted by its predicted cell-type
probabilities. Those probabilities are calibrated for the Brier score of the
cell rows, which is not necessarily the best weighting for estimating
per-type expression profiles. Here the weights are tempered separately
(signature temperature 0 = hard argmax labels, < 1 sharper, > 1 softer),
while the submitted cell probabilities and the prior p0 stay unchanged.

Cell inputs (rebuilt from the cached out-of-fold predictions): logistic
regression, scANVI, and the 0.6 scANVI + 0.4 logistic regression blend.
"""

import itertools
from dataclasses import asdict
from pathlib import Path

from codebase.experiments.cross_validation import calibrate_out_of_fold, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import BulkModelConfig, calibrated_blend, score_pipeline
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator, LogRegConfig
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig
from codebase.models.deconvolution.wcls import WCLSConfig

LOGREG_CONFIG = LogRegConfig(n_hvg=2000, C=1.0, standardise=True, seed=0)
SCANVI_CONFIG = ScanviConfig(n_hvg=2000, n_latent=30, seed=0)
SIGNATURE_TEMPERATURES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
LAMBDAS = [0.0, 0.001, 0.01]


def cell_inputs(sc, folds) -> dict:
    logreg = out_of_fold_predictions(
        "logreg", lambda: LogRegAnnotator(LOGREG_CONFIG), asdict(LOGREG_CONFIG), sc, folds, 0
    )
    scanvi = out_of_fold_predictions(
        "scanvi", lambda: ScanviAnnotator(SCANVI_CONFIG), asdict(SCANVI_CONFIG), sc, folds, 0
    )
    logreg_cells, _ = calibrate_out_of_fold(logreg, sc, "none")
    scanvi_cells, _ = calibrate_out_of_fold(scanvi, sc, "none")
    blend_cells, _ = calibrated_blend([scanvi_cells, logreg_cells], [0.6, 0.4], sc.labels())
    return {"logreg": logreg_cells, "scanvi": scanvi_cells, "blend": blend_cells}


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)

    for (name, cells), temperature, lam in itertools.product(
        cell_inputs(sc, folds).items(), SIGNATURE_TEMPERATURES, LAMBDAS
    ):
        label = f"{name}_sigT{temperature:g}_lam{lam:g}"
        if sweep.is_done(label):
            continue
        config = BulkModelConfig(
            wcls=WCLSConfig(lam=lam, weighting="inverse_variance"),
            signature_temperature=temperature,
        )
        metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells, config)
        sweep.record(
            label,
            {"cells": name, "signature_temperature": temperature, "lam": lam},
            metrics,
            fold_scores,
        )
        bulk_pred.to_csv(sweep.run_dir(label) / "oof_bulk.csv")
        sweep.log.info(
            f"{label}: S_pooled {metrics['S_pooled']:.4f}, "
            f"bulk term {metrics['bulk_term_pooled']:.4f}"
        )

    summary = sweep.summary(rank_by="S_pooled")
    sweep.log.info(
        "top configurations:\n"
        + summary.head(15)[["label", "S_pooled", "bulk_term_pooled"]].to_string()
    )


if __name__ == "__main__":
    main()
