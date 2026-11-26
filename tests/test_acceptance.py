import numpy as np
import pandas as pd
import pytest

from codebase.experiments.acceptance import (
    NK_CELLS,
    T_CELLS,
    acceptance,
    decision,
    gain_concentration,
    guards,
    nk_share_bias,
)
from codebase.features.io import CELL_TYPES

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


def tnk_cells(nk_probability: float, n: int = 10) -> np.ndarray:
    cells = np.zeros((n, len(CELL_TYPES)))
    cells[:, NK_CELLS] = nk_probability
    cells[:, T_CELLS] = 1 - nk_probability
    return cells


def test_nk_share_bias_is_predicted_minus_true_share_per_patient():
    labels = np.array([T_CELLS] * 8 + [NK_CELLS] * 2 + [T_CELLS] * 5 + [NK_CELLS] * 5)
    patients = np.array(["P1"] * 10 + ["P2"] * 10)
    cells = np.vstack([tnk_cells(0.3), tnk_cells(0.5)])
    bias = nk_share_bias(cells, labels, patients)
    assert bias["P1"] == pytest.approx(0.1)
    assert bias["P2"] == pytest.approx(0.0)


def test_gain_concentration_uses_the_net_sum_of_fold_gains():
    baseline = fold_table([0.1, 0.1, 0.1, 0.1, 0.1])
    candidate = fold_table([0.09, 0.1, 0.11, 0.08, 0.1])
    result = gain_concentration(candidate, baseline)
    # gains in S: 0.005, 0, -0.005, 0.01, 0 -> P4 supplies 0.01 / 0.01 of the net gain
    assert result["max_gain_fold"] == "P4"
    assert result["max_gain_share"] == pytest.approx(1.0)
    assert gain_concentration(baseline, baseline)["max_gain_share"] == float("inf")


def test_guards_flag_a_candidate_that_moves_the_test_nk_share_without_fold_support():
    labels = np.array(([T_CELLS] * 8 + [NK_CELLS] * 2) * 5)
    patients = np.repeat(FOLDS, 10)
    baseline_cells = np.vstack([tnk_cells(0.2)] * 5)
    candidate_cells = np.vstack([tnk_cells(0.25)] * 5)
    baseline = fold_table([0.1, 0.1, 0.1, 0.1, 0.1])
    candidate = fold_table([0.099, 0.099, 0.099, 0.099, 0.099])
    samples = np.array(["s5"] * 10)
    result = guards(
        candidate_cells,
        baseline_cells,
        candidate,
        baseline,
        labels,
        patients,
        candidate_test=tnk_cells(0.3),
        baseline_test=tnk_cells(0.2),
        test_samples=samples,
    )
    assert not result["guard_a"]  # bias 0.05 vs 0.0
    assert result["guard_b"]  # gains spread evenly over the folds
    assert result["test_nk_share_move"] == pytest.approx(0.1)
    assert result["folds_better_tnk"] == 0
    assert not result["guard_c"]
    assert not decision({"accepted": True}, result)
    same = guards(baseline_cells, baseline_cells, candidate, baseline, labels, patients)
    assert same["passed"] and decision({"accepted": True}, same)
