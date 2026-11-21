import pandas as pd

from codebase.experiments.acceptance import acceptance

FOLDS = ["P1", "P2", "P3", "P4", "P7"]


def fold_table(cell_brier: list[float]) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "cell_brier": cell_brier,
            "cell_reference_brier": 1.0,
            "bulk_brier": 0.01,
            "bulk_reference_brier": 0.1,
            "n_cells": 100,
            "n_bulk": 2,
        },
        index=FOLDS,
    )
    table["cell_term"] = table["cell_brier"]
    table["bulk_term"] = 0.1
    table["S"] = 0.5 * table["cell_term"] + 0.5 * table["bulk_term"]
    for column in ["accuracy", "macro_f1"]:
        table[column] = 0.0
    return table


def test_change_that_only_helps_the_hardest_fold_is_rejected():
    baseline = fold_table([0.1, 0.3, 0.1, 0.1, 0.1])
    candidate = fold_table([0.11, 0.1, 0.1, 0.1, 0.1])
    result = acceptance(candidate, baseline)
    assert result["delta_S_pooled"] < 0
    assert not result["accepted"]


def test_broad_improvement_is_accepted():
    baseline = fold_table([0.1, 0.3, 0.1, 0.1, 0.1])
    candidate = fold_table([0.09, 0.3, 0.09, 0.1, 0.09])
    assert acceptance(candidate, baseline)["accepted"]
