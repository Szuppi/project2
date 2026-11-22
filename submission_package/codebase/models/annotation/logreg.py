"""Pipeline A: multinomial logistic regression on log-normalised highly variable genes."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from codebase.features.cache import cells_fingerprint
from codebase.features.genes import GeneScaler, select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.normalise import log_cp10k


@dataclass
class LogRegConfig:
    n_hvg: int | None = 2000  # None keeps all genes
    C: float = 0.05
    standardise: bool = True
    max_iter: int = 2000
    seed: int = 0


class LogRegAnnotator:
    def __init__(self, config: LogRegConfig):
        self.config = config

    def _features(self, data: SingleCellData):
        normalised = log_cp10k(data.adata.X)[:, self.genes_]
        if self.scaler_ is None:
            return normalised
        return self.scaler_.transform(normalised)

    def fit(self, data: SingleCellData) -> "LogRegAnnotator":
        self.genes_ = select_hvgs(data.adata, self.config.n_hvg)
        self.scaler_ = None
        if self.config.standardise:
            fit_cells = cells_fingerprint(data.adata.obs_names) + f"_hvg{self.config.n_hvg}"
            selected = log_cp10k(data.adata.X)[:, self.genes_]
            self.scaler_ = GeneScaler().fit(selected, fit_cells)

        self.model_ = LogisticRegression(
            C=self.config.C,
            max_iter=self.config.max_iter,
            random_state=self.config.seed,
        )
        self.model_.fit(self._features(data), data.labels())
        self.n_iter_ = int(np.max(self.model_.n_iter_))
        return self

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        return self.fit(train).predict_proba(target)

    def predict_proba(self, data: SingleCellData) -> np.ndarray:
        """Probabilities over CELL_TYPES (columns in CELL_TYPES order)."""
        probs = np.zeros((data.adata.n_obs, len(CELL_TYPES)))
        probs[:, self.model_.classes_] = self.model_.predict_proba(self._features(data))
        return probs
