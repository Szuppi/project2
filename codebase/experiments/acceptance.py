"""The rule for adopting a change to the pipeline.

A candidate replaces the current best only if all three hold:

1. S_pooled improves;
2. at least `min_folds_not_worse` of the folds do not get worse (fold S);
3. S_pooled also improves with the hardest training patient left out.

The third condition keeps us from adopting changes that only help P2, whose
cell term dominates the local score but which says little about the test
patients.
"""

import pandas as pd

from codebase.experiments.cross_validation import summarise_folds

HARDEST_FOLD = "P2"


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
