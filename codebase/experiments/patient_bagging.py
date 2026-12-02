"""Bagging over training patients: average fits whose training sets each leave out one patient.

Annotators of different patients may follow slightly different conventions.
For a held-out patient P with training patients T (four in cross-validation),
the standard fit uses all of T; the subset fits use T minus one patient Q,
for every Q in T. The bagged prediction for P is

    weight_full * standard + (1 - weight_full) * mean over Q of subset_Q,

so weight_full = 1 / (|T| + 1) is the uniform average of all |T| + 1 fits
and weight_full = 0 the average of the subset fits alone.

The subset fits of all held-out patients that do not drop Q are one
leave-one-patient-out run on the cells without Q, cached like every other
out-of-fold prediction (the dropped patient is part of the cache key).
"""

from collections.abc import Callable

import numpy as np

from codebase.experiments.cross_validation import out_of_fold_predictions
from codebase.experiments.folds import Fold, leave_one_patient_out
from codebase.features.io import SingleCellData


def subset_predictions(
    model_name: str,
    make_model: Callable[[], object],
    config: dict,
    sc: SingleCellData,
    seed: int,
    log: Callable[[str], None] = print,
) -> dict[str, np.ndarray]:
    """Per dropped patient Q: out-of-fold probabilities of the cells of every other patient
    from fits on the remaining training patients (rows of Q are NaN)."""
    subsets = {}
    for dropped in sorted(set(sc.patients)):
        keep = sc.patients != dropped
        rest = sc.subset(keep)
        log(f"  subset fits without {dropped}")
        oof = out_of_fold_predictions(
            model_name,
            make_model,
            {**config, "bagging_dropped_patient": dropped},
            rest,
            leave_one_patient_out(rest),
            seed,
            log,
        )
        probs = np.full((sc.adata.n_obs, oof.probs.shape[1]), np.nan)
        probs[keep] = oof.probs
        subsets[dropped] = probs
    return subsets


def bagged(
    standard: np.ndarray,
    subsets: dict[str, np.ndarray],
    sc: SingleCellData,
    folds: list[Fold],
    weight_full: float,
) -> np.ndarray:
    """Weighted average of the standard and the subset out-of-fold predictions per fold."""
    result = np.empty_like(standard)
    for fold in folds:
        val = fold.val_cells(sc)
        others = [q for q in subsets if q not in fold.val_patients]
        subset_mean = np.mean([subsets[q][val] for q in others], axis=0)
        result[val] = weight_full * standard[val] + (1 - weight_full) * subset_mean
    return result
