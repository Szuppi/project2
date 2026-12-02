"""Gradient-boosted trees for all nine cell types on log-CP10k highly variable genes."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from codebase.features.genes import select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.normalise import log_cp10k


@dataclass
class GeneBoosterConfig:
    n_hvg: int = 2000
    max_iter: int = 300
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    l2_regularization: float = 1.0
    seed: int = 0


class GeneBooster:
    def __init__(self, config: GeneBoosterConfig):
        self.config = config

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        """Probabilities over CELL_TYPES (columns in CELL_TYPES order)."""
        genes = select_hvgs(train.adata, self.config.n_hvg)
        model = HistGradientBoostingClassifier(
            max_iter=self.config.max_iter,
            learning_rate=self.config.learning_rate,
            max_leaf_nodes=self.config.max_leaf_nodes,
            l2_regularization=self.config.l2_regularization,
            early_stopping=False,
            random_state=self.config.seed,
        ).fit(log_cp10k(train.adata.X)[:, genes].toarray(), train.labels())
        probs = model.predict_proba(log_cp10k(target.adata.X)[:, genes].toarray())
        if len(model.classes_) == len(CELL_TYPES):
            # Returned as is: its column-major layout changes the last bit of later
            # row sums, and the selected submission was made from this array.
            return probs
        full = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        full[:, model.classes_] = probs
        return full
