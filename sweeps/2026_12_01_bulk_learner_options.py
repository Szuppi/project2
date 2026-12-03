"""Training options of the pseudobulk learner inside the bulk ensemble.

The bulk model is the mean of W-CLS, the trimmed-bias W-CLS (0.3) and the
pseudobulk learner, with the cells fixed to s1. Each variant changes one
option of the learner (3000 pseudobulks per sample, 40 epochs, learning rate
1e-4, dropout 0.1, hidden layers 512-256-128).

The group "options" (seed sets 0-2) holds changes of the regularisation, the
learning rate and the size. Its smaller, shorter and more regularised variants
were worse in all three sets, so the group "capacity" goes the other way (no
dropout, more epochs, more pseudobulks, a larger network) on the new seed sets
3-5. Both groups are scored on the same 12 bulks, so "capacity" is not an
independent test.

Every variant is run with three pairs of simulation and network seeds, each
paired with the default of the same seeds. The seed sets are run one after
the other, so every variant has the same sets if the sweep is stopped. A
variant counts as better only if all three sets improve S, the mean gain is
at least 0.0003 (about three times the seed spread of one set), and the mean
S without P2 and without P7 also improves. Out-of-fold scores only: no test
predictions are made.

    python sweeps/2026_12_01_bulk_learner_options.py [options|capacity]
"""

import sys
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
from f1_submission import SubmissionConfig

from codebase.experiments.cell_pipeline import blend_out_of_fold
from codebase.experiments.cross_validation import summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import BulkModelConfig, score_pipeline
from codebase.experiments.seed_screen import Downstream
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.deconvolution.learner import LearnerConfig

BASE = LearnerConfig()
GROUPS = {
    "options": {
        "default": BASE,
        "dropout0.3": replace(BASE, dropout=0.3),
        "epochs20": replace(BASE, epochs=20),
        "lr3e-4": replace(BASE, learning_rate=3e-4),
        "small": replace(BASE, hidden=(256, 128)),
        "n1500": replace(BASE, n_per_sample=1500),
    },
    "capacity": {
        "default": BASE,
        "dropout0": replace(BASE, dropout=0.0),
        "epochs60": replace(BASE, epochs=60),
        "n6000": replace(BASE, n_per_sample=6000),
        "large": replace(BASE, hidden=(1024, 512, 256)),
    },
}
SEED_SETS = {"options": [0, 1, 2], "capacity": [3, 4, 5]}
MIN_MEAN_GAIN = 3e-4


def scores(fold_scores: pd.DataFrame) -> dict[str, float]:
    return {
        "S": summarise_folds(fold_scores)["S_pooled"],
        "S_without_P2": summarise_folds(fold_scores.drop(index="P2"))["S_pooled"],
        "S_without_P7": summarise_folds(fold_scores.drop(index="P7"))["S_pooled"],
    }


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(8)
    group = sys.argv[1] if len(sys.argv) > 1 else "options"
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    submission = SubmissionConfig()
    base, _ = blend_out_of_fold(submission.blend, sc, folds, sweep.log.info)
    cells = Downstream(submission, sc, folds)(base)

    gains = []
    for n_done, k in enumerate(SEED_SETS[group], start=1):
        for variant, learner in GROUPS[group].items():
            learner = replace(learner, simulation_seed=k, seeds=(3 * k, 3 * k + 1, 3 * k + 2))
            config = BulkModelConfig(trimmed_bias_member=0.3, learner=learner)
            metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, cells, config)
            label = f"{variant}_set{k}"
            sweep.record(label, asdict(config), metrics, fold_scores)
            sweep.log.info(f"{label}: S {metrics['S_pooled']:.5f}")
            if variant == "default":
                default_folds = fold_scores
                continue
            default, candidate = scores(default_folds), scores(fold_scores)
            row = {"variant": variant, "set": k}
            row.update({f"gain_{name}": default[name] - candidate[name] for name in default})
            row["folds_not_worse"] = int((fold_scores["S"] <= default_folds["S"]).sum())
            gains.append(row)
        table = pd.DataFrame(gains)
        table.to_csv(sweep.output_dir / f"gains_{group}.csv", index=False)
        summary = table.groupby("variant").agg(
            sets=("set", "size"),
            sets_improved=("gain_S", lambda g: int((g > 0).sum())),
            mean_gain=("gain_S", "mean"),
            mean_gain_without_P2=("gain_S_without_P2", "mean"),
            mean_gain_without_P7=("gain_S_without_P7", "mean"),
            mean_folds_not_worse=("folds_not_worse", "mean"),
        )
        summary["better"] = (
            (summary["sets_improved"] == 3)
            & (summary["mean_gain"] >= MIN_MEAN_GAIN)
            & (summary["mean_gain_without_P2"] > 0)
            & (summary["mean_gain_without_P7"] > 0)
        )
        summary.to_csv(sweep.output_dir / f"summary_{group}.csv")
        sweep.log.info(
            f"{group}, {n_done} seed sets, paired with the default:\n{summary.to_string()}"
        )


if __name__ == "__main__":
    main()
