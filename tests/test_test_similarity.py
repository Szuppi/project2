import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from codebase.experiments.cross_validation import summarise_folds
from codebase.experiments.test_similarity import (
    neighbour_votes,
    patient_weights,
    weighted_pooled_score,
)
from codebase.features.io import SingleCellData


def fold_table() -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "cell_brier": [0.05, 0.15, 0.08],
            "cell_reference_brier": [0.6, 0.7, 0.65],
            "bulk_brier": [0.001, 0.002, 0.0005],
            "bulk_reference_brier": [0.02, 0.1, 0.05],
            "n_cells": [400, 250, 350],
            "n_bulk": [2, 2, 4],
        },
        index=["P1", "P2", "P3"],
    )
    table["cell_term"] = table["cell_brier"] / table["cell_reference_brier"]
    table["bulk_term"] = table["bulk_brier"] / table["bulk_reference_brier"]
    table["S"] = 0.5 * table["cell_term"] + 0.5 * table["bulk_term"]
    table["accuracy"] = table["macro_f1"] = 0.0
    return table


def test_row_share_weights_reproduce_the_plain_pooled_cell_term():
    folds = fold_table()
    weights = (folds["n_cells"] / folds["n_cells"].sum()).to_dict()
    weighted = weighted_pooled_score(folds, weights)
    assert weighted["cell_term_weighted"] == pytest.approx(
        summarise_folds(folds)["cell_term_pooled"]
    )


def test_all_weight_on_one_fold_gives_that_folds_terms():
    folds = fold_table()
    weighted = weighted_pooled_score(folds, {"P1": 0.0, "P2": 3.0, "P3": 0.0})
    assert weighted["cell_term_weighted"] == pytest.approx(folds.loc["P2", "cell_term"])
    assert weighted["bulk_term_weighted"] == pytest.approx(folds.loc["P2", "bulk_term"])
    assert weighted["S_weighted"] == pytest.approx(folds.loc["P2", "S"])


def test_missing_fold_weight_is_an_error():
    with pytest.raises(ValueError):
        weighted_pooled_score(fold_table(), {"P1": 0.5, "P2": 0.5})


def test_test_cells_vote_for_the_patient_they_resemble():
    rng = np.random.default_rng(0)
    profile_a = np.r_[np.full(10, 20.0), np.full(10, 1.0)]
    profile_b = profile_a[::-1]

    def cells(profile, n):
        return rng.poisson(profile, size=(n, len(profile))).astype(np.float32)

    train_counts = np.vstack([cells(profile_a, 60), cells(profile_b, 40)])
    train = SingleCellData(
        ad.AnnData(
            sp.csr_matrix(train_counts), obs=pd.DataFrame({"patient": ["A"] * 60 + ["B"] * 40})
        )
    )
    test = SingleCellData(ad.AnnData(sp.csr_matrix(cells(profile_b, 30))))
    votes = neighbour_votes(train, test, n_hvg=None, n_components=5, n_neighbours=10)
    assert patient_weights(votes) == {"A": 0.0, "B": 1.0}
