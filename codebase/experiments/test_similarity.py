"""A cross-validation score reweighted towards the training patients the test cells resemble.

The plain pooled score weights every held-out row equally, so each training
patient counts in proportion to its number of cells. The Kaggle test patients
need not resemble the training patients in those proportions. Here every test
cell votes for the training patients of its k nearest training cells (PCA on
standardised log-CP10k HVGs, fit on the training cells), and the share of
votes a patient receives becomes its weight.

This is the fold-level version of the k-nearest-neighbour density-ratio
estimate: weighting every training row by how often it is a test cell's
neighbour estimates the test-set Brier score, and summing those row weights
within a fold gives exactly the patient's vote share. The fold-level version
only needs the per-fold scores that every sweep stores.

The weighted score stays pooled: each held-out row of fold f gets the weight
w_f / n_f, and the total weighted Brier score is divided by the total weighted
reference Brier score, separately for cells and bulk samples. With w_f equal
to the fold's share of rows this is the plain S_pooled. A weighted mean of
per-fold S is not used, because a fold's own bulk reference (2-4 samples) can
be tiny, and because Kaggle normalises over all test rows at once.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from codebase.features.genes import select_hvgs
from codebase.features.io import SingleCellData
from codebase.features.normalise import log_cp10k

# Vote shares from sweeps/2026_11_23_test_similarity_cv.py
# (2000 HVGs, 30 principal components, k = 15, seed 0). The training cell shares
# are P1 0.213, P2 0.137, P3 0.161, P4 0.171, P7 0.318.
TEST_SIMILARITY_WEIGHTS = {
    "P1": 0.066688,
    "P2": 0.088894,
    "P3": 0.170325,
    "P4": 0.182714,
    "P7": 0.491379,
}


def nearest_training_cells(
    train: SingleCellData,
    test: SingleCellData,
    n_hvg: int = 2000,
    n_components: int = 30,
    n_neighbours: int = 15,
    seed: int = 0,
) -> np.ndarray:
    """Indices of the nearest training cells of every test cell, shape (n_test, n_neighbours)."""
    genes = select_hvgs(train.adata, n_hvg)
    train_x = log_cp10k(train.adata.X)[:, genes].toarray()
    test_x = log_cp10k(test.adata.X)[:, genes].toarray()
    mean, std = train_x.mean(axis=0), train_x.std(axis=0)
    std[std == 0] = 1.0
    train_x = np.clip((train_x - mean) / std, -10, 10)
    test_x = np.clip((test_x - mean) / std, -10, 10)

    pca = PCA(n_components=n_components, svd_solver="full", random_state=seed).fit(train_x)
    index = NearestNeighbors(n_neighbors=n_neighbours).fit(pca.transform(train_x))
    return index.kneighbors(pca.transform(test_x), return_distance=False)


def neighbour_votes(train: SingleCellData, test: SingleCellData, **embedding) -> pd.DataFrame:
    """Per test cell, the share of its nearest training cells that come from each training patient."""
    neighbour_patients = train.patients[nearest_training_cells(train, test, **embedding)]
    votes = {p: (neighbour_patients == p).mean(axis=1) for p in sorted(set(train.patients))}
    return pd.DataFrame(votes, index=test.adata.obs_names)


def patient_weights(votes: pd.DataFrame) -> dict[str, float]:
    """Mean vote share over all test cells, so every test cell counts once, as on Kaggle."""
    return {patient: float(share) for patient, share in votes.mean().items()}


def weighted_pooled_score(fold_scores: pd.DataFrame, weights: dict[str, float]) -> dict[str, float]:
    """Pooled cell, bulk and total score with the rows of fold f weighted by weights[f] / n_f."""
    fold_weights = pd.Series(weights, dtype=float).reindex(fold_scores.index)
    if fold_weights.isna().any():
        missing = fold_weights.index[fold_weights.isna()].tolist()
        raise ValueError(f"no weight for folds {missing}")
    fold_weights = fold_weights / fold_weights.sum()

    summary = {}
    for block in ["cell", "bulk"]:
        total = (fold_weights * fold_scores[f"{block}_brier"]).sum()
        reference = (fold_weights * fold_scores[f"{block}_reference_brier"]).sum()
        summary[f"{block}_term_weighted"] = float(total / reference)
    summary["S_weighted"] = (
        0.5 * summary["cell_term_weighted"] + 0.5 * summary["bulk_term_weighted"]
    )
    return summary
