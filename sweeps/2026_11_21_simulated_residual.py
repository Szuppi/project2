"""Pipeline 3: pseudobulk simulation for gene weights (C) and a learned W-CLS correction (A).

Cells are fixed to the current best out-of-fold cell probabilities (5-seed
scANVI blend + T/NK/Myofibroblast specialist, beta 0.25). For every fold,
500 pseudobulks per training sample are simulated and deconvolved with the
own-sample W-CLS. Axes:

- gene weights from the real training bulks (as before) or from the
  simulated residuals;
- plain W-CLS or with the ridge correction trained on the simulations.

"real, uncorrected" is the current bulk model and serves as the baseline of
the acceptance rule.
"""

import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.acceptance import acceptance
from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import BlendConfig, blend_out_of_fold
from codebase.experiments.cross_validation import out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.residual_pipeline import (
    WEIGHT_SOURCES,
    ResidualModelConfig,
    deconvolve_out_of_fold,
    score_bulk_predictions,
)
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)

BASE = BlendConfig(n_scanvi_seeds=5, scanvi_weight=0.8)
SPECIALIST = SpecialistConfig(group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False)
BETA = 0.25


def best_cells(sc, folds, log) -> np.ndarray:
    base, _ = blend_out_of_fold(BASE, sc, folds, log)
    specialist = out_of_fold_predictions(
        "specialist", partial(GroupSpecialist, SPECIALIST), asdict(SPECIALIST), sc, folds, 0
    ).probs
    refined = refine_with_specialist(base, specialist, SPECIALIST.group, BETA)
    return apply_temperature(refined, fit_temperature(refined, sc.labels()))


def label_of(weights_from: str, corrected: bool) -> str:
    return f"weights_{weights_from}_corr{int(corrected)}"


def simulation_diagnostics(models: dict) -> dict:
    diagnostics = {}
    for fold_name, model in models.items():
        sims = model.simulated_
        estimate = model.simulated_estimate_
        truth = sims.proportions.loc[estimate.index].to_numpy()
        diagnostics[fold_name] = {
            "dirichlet_alpha": model.simulator_.alpha_,
            "cell_count_range": [
                int(model.simulator_.cell_counts_.min()),
                int(model.simulator_.cell_counts_.max()),
            ],
            "simulated_wcls_brier": float(((estimate.to_numpy() - truth) ** 2).sum(axis=1).mean()),
            "ridge_alpha": model.corrector_.alpha_,
            "ridge_validation_brier": {
                str(k): v for k, v in model.corrector_.validation_brier_.items()
            },
        }
    return diagnostics


def evaluate(sweep, sc, bulk, folds, cells) -> None:
    for weights_from in WEIGHT_SOURCES:
        labels = [label_of(weights_from, corrected) for corrected in (False, True)]
        if all(sweep.is_done(label) for label in labels):
            continue
        sweep.log.info(f"gene weights from {weights_from}: simulating and fitting")
        config = ResidualModelConfig(weights_from=weights_from)
        predictions, models = deconvolve_out_of_fold(sc, bulk, folds, cells, config)
        diagnostics = simulation_diagnostics(models)
        for corrected, bulk_pred in predictions.items():
            label = label_of(weights_from, corrected)
            metrics, fold_scores = score_bulk_predictions(sc, bulk, folds, cells, bulk_pred)
            record = {"weights_from": weights_from, "corrected": corrected, **asdict(config)}
            sweep.record(label, record, metrics, fold_scores)
            run_dir = sweep.run_dir(label)
            bulk_pred.to_csv(run_dir / "oof_bulk.csv")
            (run_dir / "simulation_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
            sweep.log.info(
                f"{label}: S_pooled {metrics['S_pooled']:.4f} "
                f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f})"
            )
        sweep.log.info("simulation diagnostics:\n" + json.dumps(diagnostics, indent=2))


def compare(sweep, summary) -> None:
    def folds_of(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    baseline = label_of("real", False)
    comparison = {
        label: acceptance(folds_of(label), folds_of(baseline))
        for label in summary["label"]
        if label != baseline
    }
    (sweep.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    sweep.log.info(f"acceptance against {baseline}:\n" + json.dumps(comparison, indent=2))


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    cells = best_cells(sc, folds, sweep.log.info)
    evaluate(sweep, sc, bulk, folds, cells)
    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_mean", "S_std"]
    sweep.log.info("configurations:\n" + summary[columns].to_string())
    compare(sweep, summary)


if __name__ == "__main__":
    main()
