"""Multinomial logistic regression on whether each highly variable gene is detected.

Features are 1[count > 0] for the same 2000 HVGs as the base logistic
regression, standardised with the training cells' mean and SD. Binarised
expression keeps nearly all cell-type information in scRNA-seq (Bouland,
Mahfouz & Reinders, Genome Biology 24:86, 2023) and is insensitive to
expression level and sequencing depth, so its errors can differ from those of
the log-CP10k model. It is meant as an additional pool member.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from codebase.features.cache import cells_fingerprint
from codebase.features.genes import GeneScaler, select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData


@dataclass
class DetectionLogRegConfig:
    n_hvg: int = 2000
    C: float = 0.1
    max_iter: int = 2000
    seed: int = 0


def detected(data: SingleCellData, genes: np.ndarray) -> np.ndarray:
    return (data.adata.X[:, genes] > 0).astype(np.float32).toarray()


class DetectionLogRegAnnotator:
    def __init__(self, config: DetectionLogRegConfig):
        self.config = config

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        self.genes_ = select_hvgs(train.adata, self.config.n_hvg)
        train_features = detected(train, self.genes_)
        fingerprint = cells_fingerprint(train.adata.obs_names) + f"_detected_hvg{self.config.n_hvg}"
        self.scaler_ = GeneScaler().fit(train_features, fingerprint)
        self.model_ = LogisticRegression(
            C=self.config.C, max_iter=self.config.max_iter, random_state=self.config.seed
        )
        self.model_.fit(self.scaler_.transform(train_features), train.labels())

        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        target_features = self.scaler_.transform(detected(target, self.genes_))
        probs[:, self.model_.classes_] = self.model_.predict_proba(target_features)
        return probs
