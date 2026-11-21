"""Fifteen scANVI seeds (held-out patient as the only unlabelled pool), end to end.

2026_11_21_scanvi_test_pool rejected the Kaggle test cells in the CV pool, so
the seeds 5-14 are trained with the same setup as seeds 0-4. For 5, 10 and 15
averaged seeds, the blend weight and the specialist strength are re-checked;
every configuration is compared with the current best (5 seeds, w 0.8,
beta 0.25) by the acceptance rule.
"""

import itertools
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
from codebase.experiments.metrics import confusion_table
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)

N_SEEDS = [5, 10, 15]
SCANVI_WEIGHTS = [0.7, 0.8, 0.9, 1.0]
BETAS = [0.1, 0.25, 0.4]
SPECIALIST = SpecialistConfig(group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False)
CURRENT_BEST = (5, 0.8, 0.25)


def label_of(n_seeds: int, weight: float, beta: float) -> str:
    return f"seeds{n_seeds}_w{weight}_beta{beta:g}"


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    specialist = out_of_fold_predictions(
        "specialist", partial(GroupSpecialist, SPECIALIST), asdict(SPECIALIST), sc, folds, 0
    ).probs
    for n_seeds, weight in itertools.product(sorted(N_SEEDS, reverse=True), SCANVI_WEIGHTS):
        config = BlendConfig(n_scanvi_seeds=n_seeds, scanvi_weight=weight)
        sweep.log.info(f"{n_seeds} seeds, scANVI weight {weight}")
        base, _ = blend_out_of_fold(config, sc, folds, sweep.log.info)
        for beta in BETAS:
            label = label_of(n_seeds, weight, beta)
            if sweep.is_done(label):
                continue
            refined = refine_with_specialist(base, specialist, SPECIALIST.group, beta)
            temperature = fit_temperature(refined, labels)
            cells = apply_temperature(refined, temperature)
            metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
            metrics["temperature"] = temperature
            sweep.record(label, {"beta": beta, **asdict(config)}, metrics, fold_scores)
            run_dir = sweep.run_dir(label)
            np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
            bulk_pred.to_csv(run_dir / "oof_bulk.csv")
            confusion_table(cells, labels).to_csv(run_dir / "confusion.csv")
            sweep.log.info(
                f"{label}: S_pooled {metrics['S_pooled']:.4f} "
                f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f})"
            )


def compare(sweep, summary) -> None:
    def folds_of(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    baseline = label_of(*CURRENT_BEST)
    comparison = {
        label: acceptance(folds_of(label), folds_of(baseline))
        for label in summary["label"].head(10)
        if label != baseline
    }
    (sweep.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    sweep.log.info(f"acceptance against {baseline}:\n" + json.dumps(comparison, indent=2))


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    evaluate(sweep, sc, bulk, folds)
    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_mean", "S_std"]
    sweep.log.info("top configurations:\n" + summary.head(15)[columns].to_string())
    compare(sweep, summary)


if __name__ == "__main__":
    main()
