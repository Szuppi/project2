"""The rule for adopting a change to the pipeline.

A candidate replaces the current best only if all three hold:

1. S_pooled improves;
2. at least `min_folds_not_worse` of the folds do not get worse (fold S);
3. S_pooled also improves with the hardest training patient left out.

The third condition keeps us from adopting changes that only help P2, whose
cell term dominates the local score but which says little about the test
patients.

`guards` adds three checks on the T/NK boundary (analyst cycle 4). The second
and third Kaggle submissions beat the first on every or nearly every fold and
still scored worse on Kaggle; their gains came mostly from one patient's T/NK
boundary and they raised the predicted NK share. A candidate passes the
guards only if

(a) the mean over patients of |predicted - true NK share| among the cells
    whose true label is T or NK does not grow (predicted share = mean of
    P(NK) / (P(T) + P(NK)));
(b) no single fold supplies more than half of the summed fold gain
    (gain = baseline S - candidate S, summed over all folds);
(c) if test predictions are given: when the mean predicted NK share among the
    test cells of sample s5 predicted T or NK moves by more than 0.005, at
    least 4 of the 5 folds have a better T/NK term (the cell Brier summed over
    the true T or NK cells, normalised like the fold's cell term and halved
    as in S).

`decision` combines `acceptance` and `guards`.
"""

import numpy as np
import pandas as pd

from codebase.experiments.cross_validation import summarise_folds
from codebase.features.io import CELL_TYPES

HARDEST_FOLD = "P2"
T_CELLS, NK_CELLS = CELL_TYPES.index("T_cells"), CELL_TYPES.index("NK_cells")
MAX_FOLD_GAIN_SHARE = 0.5
TEST_SAMPLE = "s5"
MAX_TEST_NK_SHARE_MOVE = 0.005
MIN_FOLDS_BETTER_TNK = 4


def acceptance(
    candidate_folds: pd.DataFrame,
    baseline_folds: pd.DataFrame,
    min_folds_not_worse: int = 3,
    excluded_fold: str = HARDEST_FOLD,
) -> dict:
    candidate, baseline = summarise_folds(candidate_folds), summarise_folds(baseline_folds)
    candidate_rest = summarise_folds(candidate_folds.drop(index=excluded_fold))
    baseline_rest = summarise_folds(baseline_folds.drop(index=excluded_fold))
    folds_not_worse = int(
        (candidate_folds["S"] <= baseline_folds.loc[candidate_folds.index, "S"]).sum()
    )
    result = {
        "delta_S_pooled": candidate["S_pooled"] - baseline["S_pooled"],
        "folds_not_worse": folds_not_worse,
        f"delta_S_pooled_without_{excluded_fold}": candidate_rest["S_pooled"]
        - baseline_rest["S_pooled"],
    }
    result["accepted"] = bool(
        result["delta_S_pooled"] < 0
        and folds_not_worse >= min_folds_not_worse
        and result[f"delta_S_pooled_without_{excluded_fold}"] < 0
    )
    return result


def nk_share(cells: np.ndarray) -> np.ndarray:
    """P(NK) / (P(T) + P(NK)) of every cell."""
    return cells[:, NK_CELLS] / (cells[:, T_CELLS] + cells[:, NK_CELLS])


def nk_share_bias(cells: np.ndarray, labels: np.ndarray, patients: np.ndarray) -> pd.Series:
    """Per patient, mean predicted NK share minus true NK share among the true T and NK cells."""
    true_tnk = np.isin(labels, [T_CELLS, NK_CELLS])
    bias = {}
    for patient in np.unique(patients):
        mask = true_tnk & (patients == patient)
        bias[patient] = nk_share(cells[mask]).mean() - (labels[mask] == NK_CELLS).mean()
    return pd.Series(bias)


def tnk_terms(
    cells: np.ndarray, labels: np.ndarray, patients: np.ndarray, fold_scores: pd.DataFrame
) -> pd.Series:
    """Per fold, the part of S contributed by the cell Brier of the true T and NK cells."""
    brier = ((cells - np.eye(len(CELL_TYPES))[labels]) ** 2).sum(axis=1)
    true_tnk = np.isin(labels, [T_CELLS, NK_CELLS])
    terms = {}
    for patient in fold_scores.index:
        mask = patients == patient
        reference = fold_scores.loc[patient, "cell_reference_brier"] * mask.sum()
        terms[patient] = 0.5 * brier[mask & true_tnk].sum() / reference
    return pd.Series(terms)


def gain_concentration(candidate_folds: pd.DataFrame, baseline_folds: pd.DataFrame) -> dict:
    """The fold with the largest gain and its share of the summed gain (inf if the sum is <= 0)."""
    gains = baseline_folds.loc[candidate_folds.index, "S"] - candidate_folds["S"]
    total = gains.sum()
    return {
        "max_gain_fold": str(gains.idxmax()),
        "max_gain_share": float(gains.max() / total) if total > 0 else float("inf"),
    }


def sample_nk_share(cells: np.ndarray, samples: np.ndarray, sample: str = TEST_SAMPLE) -> float:
    """Mean predicted NK share among the cells of `sample` whose argmax is T or NK."""
    mask = (samples == sample) & np.isin(cells.argmax(axis=1), [T_CELLS, NK_CELLS])
    return float(nk_share(cells[mask]).mean())


def guards(
    candidate_cells: np.ndarray,
    baseline_cells: np.ndarray,
    candidate_folds: pd.DataFrame,
    baseline_folds: pd.DataFrame,
    labels: np.ndarray,
    patients: np.ndarray,
    candidate_test: np.ndarray | None = None,
    baseline_test: np.ndarray | None = None,
    test_samples: np.ndarray | None = None,
) -> dict:
    """Guards (a)-(c) of the module docstring on out-of-fold (and optionally test) cells."""
    bias_candidate = nk_share_bias(candidate_cells, labels, patients).abs().mean()
    bias_baseline = nk_share_bias(baseline_cells, labels, patients).abs().mean()
    concentration = gain_concentration(candidate_folds, baseline_folds)
    tnk_better = int(
        (
            tnk_terms(candidate_cells, labels, patients, candidate_folds)
            < tnk_terms(baseline_cells, labels, patients, baseline_folds)
        ).sum()
    )
    result = {
        "nk_share_bias": float(bias_candidate),
        "nk_share_bias_baseline": float(bias_baseline),
        "guard_a": bool(bias_candidate <= bias_baseline),
        **concentration,
        "guard_b": bool(concentration["max_gain_share"] <= MAX_FOLD_GAIN_SHARE),
        "folds_better_tnk": tnk_better,
        "test_nk_share_move": None,
        "guard_c": True,
    }
    if candidate_test is not None:
        move = sample_nk_share(candidate_test, test_samples) - sample_nk_share(
            baseline_test, test_samples
        )
        result["test_nk_share_move"] = move
        result["guard_c"] = bool(
            abs(move) <= MAX_TEST_NK_SHARE_MOVE or tnk_better >= MIN_FOLDS_BETTER_TNK
        )
    result["passed"] = result["guard_a"] and result["guard_b"] and result["guard_c"]
    return result


def decision(acceptance_result: dict, guard_result: dict) -> bool:
    """A candidate is adopted only if it passes the acceptance rule and every guard."""
    return bool(acceptance_result["accepted"] and guard_result["passed"])
