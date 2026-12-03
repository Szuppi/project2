"""The three members of the bulk ensemble alone, in pairs and all together.

The bulk ensemble of 2026_11_27_bulk_ensemble averages three estimates of the
bulk proportions:

- wcls: W-CLS against the own-sample signature with the median gene bias (s1);
- trim0.3: the same with a 30 % trimmed-mean gene bias;
- learner_x3: the pseudobulk learner (bias jitter 0.5), three replicates of
  three networks each.

The cell probabilities are fixed to the s1 out-of-fold cells (the blend and
specialist of f1_submission.SubmissionConfig, all predictions cache hits), so
the cell term is that of s1 and only the bulk term changes. Every member is
fit once per fold, and every subset of members is scored as their equal-weight
mean. The mean of all three is the bulk model of the selected submission.

The learner is trained on the GPU. Its networks are deterministic there but
give other numbers on a CPU.

Output per variant: logs/sweep_outputs/2026_11_27_bulk_members/<label>/oof_bulk.csv,
the out-of-fold proportions of the 12 training bulks.
"""

from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import torch
from f1_submission import SubmissionConfig

from codebase.experiments.bulk_members import MEMBERS, member_mean, members_out_of_fold
from codebase.experiments.cell_pipeline import blend_out_of_fold
from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import BulkModelConfig
from codebase.experiments.seed_screen import Downstream
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.deconvolution.learner import LearnerConfig

CONFIG = BulkModelConfig(trimmed_bias_member=0.3, learner=LearnerConfig(replicates=3))
NAMES = {"wcls": "wcls", "trimmed": "trim0.3", "learner": "learner_x3"}


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA GPU is needed: the learner gives different results on a CPU")
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(6)
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    submission = SubmissionConfig()
    base, _ = blend_out_of_fold(submission.blend, sc, folds, sweep.log.info)
    cells = Downstream(submission, sc, folds)(base)

    sweep.log.info("fitting the three members on every fold")
    tables = members_out_of_fold(sc, bulk, folds, cells, CONFIG)
    for size in range(1, len(MEMBERS) + 1):
        for names in combinations(MEMBERS, size):
            label = "+".join(NAMES[name] for name in names)
            prediction = member_mean(tables, list(names))
            fold_scores = score_folds(cells, prediction, sc, bulk, folds)
            metrics = summarise_folds(fold_scores)
            sweep.record(label, {"members": list(names), **asdict(CONFIG)}, metrics, fold_scores)
            prediction.to_csv(sweep.run_dir(label) / "oof_bulk.csv")
            sweep.log.info(
                f"{label}: S {metrics['S_pooled']!r}, bulk term {metrics['bulk_term_pooled']!r}"
            )
    sweep.summary()


if __name__ == "__main__":
    main()
