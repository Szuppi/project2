"""Removal of the part of a sample's mean expression that its composition does not explain.

A sample's mean expression m_s differs from the training mean for two
reasons: it holds other cell types in other proportions, and its cells are
shifted as a whole (patient, dissociation, depth). Plain per-sample
centring removes both and so erases composition, which carries label
information. Here only the second part is removed:

    offset_s = m_s - sum_k pi_sk mu_k,      x' = x - gamma * offset_s,

with mu_k the training mean of type k and pi_s the composition of sample s:
the true label shares for training samples and the mean predicted
probabilities for target samples, so the correction needs no target labels.
This is a composition-aware analogue of per-domain re-centring (AdaBN, and
the alignment step before pseudo-labelling in Liao, Tsiligkaridis & Kulis,
arXiv:2205.13508, 2022).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.normalise import log_cp10k


def type_means(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean feature vector of every cell type (rows in CELL_TYPES order; zeros if absent)."""
    means = np.zeros((len(CELL_TYPES), features.shape[1]), dtype=features.dtype)
    for k in np.unique(labels):
        means[k] = features[labels == k].mean(axis=0)
    return means


def remove_composition_shift(
    features: np.ndarray,
    groups: np.ndarray,
    composition: np.ndarray,
    means: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Subtract gamma times the composition-unexplained mean offset of every group of cells."""
    corrected = np.array(features, dtype=np.float32, copy=True)
    for group in np.unique(groups):
        mask = groups == group
        expected = composition[mask].mean(axis=0) @ means
        corrected[mask] -= gamma * (features[mask].mean(axis=0) - expected)
    return corrected


@dataclass
class CompositionShift:
    """The correction with its strength and the predicted probabilities of the target cells.

    `target_probs` is indexed by cell barcode with CELL_TYPES columns, so one
    table can serve every fold.
    """

    gamma: float
    target_probs: pd.DataFrame

    def apply(
        self,
        train_features: np.ndarray,
        train: SingleCellData,
        target_features: np.ndarray,
        target: SingleCellData,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corrected features of all training cells and of the target cells (per sample)."""
        labels = train.labels()
        means = type_means(train_features, labels)
        one_hot = np.eye(len(CELL_TYPES))[labels]
        probs = self.target_probs.loc[target.adata.obs_names, CELL_TYPES].to_numpy()
        return (
            remove_composition_shift(train_features, train.samples, one_hot, means, self.gamma),
            remove_composition_shift(target_features, target.samples, probs, means, self.gamma),
        )

    def gene_blocks(
        self, train: SingleCellData, target: SingleCellData, genes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corrected log-CP10k of `genes` for all training cells and for the target cells."""
        return self.apply(
            log_cp10k(train.adata.X)[:, genes].toarray(),
            train,
            log_cp10k(target.adata.X)[:, genes].toarray(),
            target,
        )
