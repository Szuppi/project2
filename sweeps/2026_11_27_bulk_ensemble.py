"""Bulk ensembles on top of s1: W-CLS averaged with a trimmed-bias W-CLS and a pseudobulk learner.

The cell probabilities are fixed to s1 (out of fold: the blend and specialist
of SubmissionConfig(), all scANVI predictions cache hits; test: the s1
test_cells.npz, which predict_test(SubmissionConfig()) reproduces to 1e-16).
Only the bulk model changes, so the cell term and the T/NK guards (a) and (c)
are those of s1. For every configuration: out-of-fold scores, the acceptance
rule against s1, the gain concentration (guard b), S without P7, the test bulk
predictions and their movement against the s1 test bulks.
"""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from run_submission import SubmissionConfig

from codebase.experiments.acceptance import acceptance, gain_concentration
from codebase.experiments.cell_pipeline import blend_out_of_fold
from codebase.experiments.cross_validation import summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import (
    BulkModelConfig,
    deconvolve_test,
    score_pipeline,
)
from codebase.experiments.seed_screen import Downstream
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.models.deconvolution.learner import LearnerConfig
from codebase.paths import SWEEP_OUTPUT_DIR

S1_DIR = SWEEP_OUTPUT_DIR / "2026_11_21_final_fit_protocols/seeds15_w0.8_beta0.25_per_patient"
LEARNER = LearnerConfig()
CONFIGS = {
    "s1": BulkModelConfig(),
    "trim0.3": BulkModelConfig(trimmed_bias_member=0.3),
    "learner": BulkModelConfig(learner=LEARNER),
    "trim0.3_learner": BulkModelConfig(trimmed_bias_member=0.3, learner=LEARNER),
    "trim0.3_learner_jitter1": BulkModelConfig(
        trimmed_bias_member=0.3, learner=replace(LEARNER, bias_jitter=1.0)
    ),
    "trim0.3_learner_rep1": BulkModelConfig(
        trimmed_bias_member=0.3, learner=replace(LEARNER, simulation_seed=1, seeds=(3, 4, 5))
    ),
    "trim0.3_learner_rep2": BulkModelConfig(
        trimmed_bias_member=0.3, learner=replace(LEARNER, simulation_seed=2, seeds=(6, 7, 8))
    ),
    "trim0.3_learner_x3": BulkModelConfig(
        trimmed_bias_member=0.3, learner=replace(LEARNER, replicates=3)
    ),
}


def test_move(pred: pd.DataFrame, base: pd.DataFrame, samples: pd.Series) -> dict:
    sq = ((pred.loc[base.index].to_numpy() - base.to_numpy()) ** 2).sum(axis=1)
    sq = pd.Series(sq, index=base.index)
    return {s: float(sq[samples.loc[base.index] == s].mean()) for s in sorted(set(samples))}


def main() -> None:
    pin_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
    labels = sys.argv[2:] or list(CONFIGS)
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    folds = leave_one_patient_out(sc)
    submission = SubmissionConfig()
    base, _ = blend_out_of_fold(submission.blend, sc, folds, sweep.log.info)
    cells = Downstream(submission, sc, folds)(base)
    test_cells = np.load(S1_DIR / "test_cells.npz")["probs"]
    s1_test = pd.read_csv(S1_DIR / "submission.csv").set_index("id")
    s1_test = s1_test.loc[test_bulk.metadata.index, CELL_TYPES]
    samples = test_bulk.metadata["sample"]
    _, s1_folds, _ = score_pipeline(sc, bulk, folds, cells, CONFIGS["s1"])
    s1_rest = summarise_folds(s1_folds.drop(index="P7"))["S_pooled"]
    for label in labels:
        config = CONFIGS[label]
        sweep.log.info(f"{label}: {asdict(config)}")
        metrics, fold_scores, oof = score_pipeline(sc, bulk, folds, cells, config)
        test_pred = deconvolve_test(sc, bulk, test_sc, test_cells, test_bulk, config)
        run_dir = sweep.run_dir(label)
        oof.to_csv(run_dir / "oof_bulk.csv")
        test_pred.to_csv(run_dir / "test_bulk.csv")
        result = {
            "S_pooled": metrics["S_pooled"],
            "bulk_term_pooled": metrics["bulk_term_pooled"],
            "acceptance": acceptance(fold_scores, s1_folds),
            "gain_concentration": gain_concentration(fold_scores, s1_folds),
            "delta_S_without_P7": summarise_folds(fold_scores.drop(index="P7"))["S_pooled"]
            - s1_rest,
            "fold_delta_S": (fold_scores["S"] - s1_folds["S"]).to_dict(),
            "fold_bulk_term": fold_scores["bulk_term"].to_dict(),
            "test_move": test_move(test_pred, s1_test, samples),
            "max_abs_test_diff_to_s1": float(
                np.abs(test_pred.to_numpy() - s1_test.to_numpy()).max()
            ),
        }
        sweep.record(label, asdict(config), metrics, fold_scores)
        (run_dir / "comparison.json").write_text(json.dumps(result, indent=2, default=str))
        sweep.log.info(f"{label}: " + json.dumps(result, default=str))


if __name__ == "__main__":
    main()
