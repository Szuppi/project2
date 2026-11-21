"""Kaggle test cells in scANVI's unlabelled pool during cross-validation.

So far each CV fold trained scANVI on the training patients with only the
held-out patient as unlabelled cells, while the final fit uses the four
Kaggle test samples as unlabelled cells. Here the test cells (expression only)
are added to the unlabelled pool of every fold. Both pools are run with the
same 5 seeds and scored end to end: blend with logistic regression, T/NK/
Myofibroblast specialist, own-sample W-CLS bulk. The best configuration of
each pool is compared with the acceptance rule.
"""

import itertools
import json
from dataclasses import asdict, replace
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
from codebase.models.annotation.scanvi import UNLABELLED_POOLS, ScanviConfig
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)
from codebase.paths import METRICS_DIR

N_SEEDS = 5
SCANVI_WEIGHTS = [0.6, 0.7, 0.8, 0.9, 1.0]
BETAS = [0.0, 0.1, 0.25, 0.4]
SPECIALIST = SpecialistConfig(group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False)
CURRENT_BEST = ("target", 0.8, 0.25)


def blend_config(pool: str, weight: float) -> BlendConfig:
    scanvi = replace(ScanviConfig(n_hvg=2000, n_latent=30), unlabelled_pool=pool)
    return BlendConfig(scanvi=scanvi, n_scanvi_seeds=N_SEEDS, scanvi_weight=weight)


def label_of(pool: str, weight: float, beta: float) -> str:
    return f"pool_{pool}_w{weight}_beta{beta:g}"


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    specialist = out_of_fold_predictions(
        "specialist", partial(GroupSpecialist, SPECIALIST), asdict(SPECIALIST), sc, folds, 0
    ).probs
    for pool, weight in itertools.product(UNLABELLED_POOLS, SCANVI_WEIGHTS):
        sweep.log.info(f"pool {pool}, scANVI weight {weight}")
        config = blend_config(pool, weight)
        base, _ = blend_out_of_fold(config, sc, folds, sweep.log.info)
        for beta in BETAS:
            label = label_of(pool, weight, beta)
            if sweep.is_done(label):
                continue
            refined = refine_with_specialist(base, specialist, SPECIALIST.group, beta)
            temperature = fit_temperature(refined, labels)
            cells = apply_temperature(refined, temperature)
            metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
            metrics["temperature"] = temperature
            record = {"unlabelled_pool": pool, "beta": beta, **asdict(config)}
            sweep.record(label, record, metrics, fold_scores)
            run_dir = sweep.run_dir(label)
            np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
            bulk_pred.to_csv(run_dir / "oof_bulk.csv")
            confusion_table(cells, labels).to_csv(run_dir / "confusion.csv")
            sweep.log.info(
                f"{label}: S_pooled {metrics['S_pooled']:.4f} "
                f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f})"
            )


def compare_pools(sweep, summary) -> None:
    def folds_of(label):
        return pd.read_csv(METRICS_DIR / sweep.name / f"{label}_folds.csv", index_col=0)

    baseline = label_of(*CURRENT_BEST)
    best_test_pool = summary[summary["unlabelled_pool"] == "target_and_test"].iloc[0]["label"]
    best_target_pool = summary[summary["unlabelled_pool"] == "target"].iloc[0]["label"]
    comparison = {
        "baseline": baseline,
        "best_target_pool": best_target_pool,
        "best_target_and_test_pool": best_test_pool,
        "test_pool_vs_baseline": acceptance(folds_of(best_test_pool), folds_of(baseline)),
        "test_pool_vs_best_target_pool": acceptance(
            folds_of(best_test_pool), folds_of(best_target_pool)
        ),
    }
    (sweep.output_dir / "pool_comparison.json").write_text(json.dumps(comparison, indent=2))
    sweep.log.info("pool comparison:\n" + json.dumps(comparison, indent=2))


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    evaluate(sweep, sc, bulk, folds)
    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_mean", "S_std"]
    sweep.log.info("top configurations:\n" + summary.head(15)[columns].to_string())
    compare_pools(sweep, summary)


if __name__ == "__main__":
    main()
