"""Test predictions of named alternatives to the default configuration of f1_submission.py.

    python sweeps/named_submissions.py <name>

runs `predict_test` of f1_submission.py (scANVI once per test patient) with
the named configuration and writes submission.csv, final_fit.json and
sweep.log to logs/sweep_outputs/kaggle_submissions/<folder>/. The default of
f1_submission.py is not changed by this script, and an existing
submission.csv in the folder is never overwritten.

Names:
- s2_dev_best: the second Kaggle submission (out-of-fold S 0.04732, Kaggle
  0.05354): the default with the group specialist at C 0.01 with the stress
  feature, followed by the cytotoxic NK vs T specialist (soft gate, C 0.1,
  beta 0.25).
- arches: the scArches architecture of 2026_11_24_arches_15_seeds (layer norm,
  encoder covariates, dropout 0.2) on 15 scANVI seeds, blend weight 0.9, group
  specialist beta 0.4, everything else as s2_dev_best (out-of-fold S 0.04632,
  Kaggle 0.05556).
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from f1_submission import SubmissionConfig, predict_test, write_outputs

from codebase.experiments.cell_pipeline import BlendConfig
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.models.annotation.cytotoxic import CytotoxicConfig
from codebase.models.annotation.scanvi import ScanviConfig
from codebase.models.annotation.specialist import LYMPHOID_CONFUSION, SpecialistConfig
from codebase.paths import DATA_DIR, SWEEP_OUTPUT_DIR

ARCHES = ScanviConfig(
    n_hvg=2000,
    n_latent=30,
    use_batch_norm="none",
    use_layer_norm="both",
    encode_covariates=True,
    dropout_rate=0.2,
)


def s2_dev_best() -> SubmissionConfig:
    specialist = SpecialistConfig(
        group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False, C=0.01
    )
    cytotoxic = CytotoxicConfig(gate="soft", n_genes_per_type=50, use_modules=False, C=0.1)
    return replace(
        SubmissionConfig(),
        specialist=specialist,
        stress_feature=True,
        cytotoxic=cytotoxic,
        cytotoxic_beta=0.25,
    )


def arches() -> SubmissionConfig:
    blend = BlendConfig(n_scanvi_seeds=15, scanvi_weight=0.9, scanvi=ARCHES)
    return replace(s2_dev_best(), blend=blend, beta=0.4)


NAMED = {
    "s2_dev_best": ("2_dev_best_cv0.04732", s2_dev_best),
    "arches": ("3_arches_cv0.04632", arches),
}


def validate(path: Path) -> str:
    """Compare a submission file with sample_submission.csv; returns a one-line report."""
    submission = pd.read_csv(path)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    values = submission[CELL_TYPES].to_numpy()
    assert list(submission.columns) == list(sample.columns), "column order"
    assert submission["id"].tolist() == sample["id"].tolist(), "id order"
    assert not np.isnan(values).any(), "NaN"
    assert (values >= 0).all(), "negative"
    row_sums = values.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6), "row sums"
    return (
        f"{len(submission)} rows, ids and columns as in sample_submission, no NaN, "
        f"row sums within {np.abs(row_sums - 1).max():.2e} of 1"
    )


def main() -> None:
    pin_threads()
    folder, make_config = NAMED[sys.argv[1]]
    existing = SWEEP_OUTPUT_DIR / "kaggle_submissions" / folder / "submission.csv"
    if existing.exists():
        raise SystemExit(f"{existing} exists; move it away to refit")
    sweep = Sweep(f"kaggle_submissions/{folder}")
    config = make_config()
    sweep.log.info(f"named configuration {sys.argv[1]}: {config}")
    sc, bulk = load_single_cell("train"), load_bulk("train")
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    cells, bulk_pred, temperatures = predict_test(
        config, sc, bulk, test_sc, test_bulk, sweep.log.info
    )
    path = write_outputs(
        sweep.output_dir, config, test_sc, test_bulk, cells, bulk_pred, temperatures
    )
    sweep.log.info(f"submission written to {path}")
    sweep.log.info(f"validation: {validate(path)}")


if __name__ == "__main__":
    main()
