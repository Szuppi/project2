"""Our nine classes from the decision scores of pretrained CellTypist models.

A multinomial logistic regression maps the standardised CellTypist decision
scores (98 fine immune types of Immune_All_Low, optionally also the 32 of
Immune_All_High) to our cell types. CellTypist itself is fixed, so only this
mapping is fit on the training fold. Its out-of-fold probabilities enter the
blend as a third model.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from codebase.features.celltypist_scores import celltypist_scores
from codebase.features.io import CELL_TYPES, SingleCellData


@dataclass
class CellTypistStackConfig:
    models: tuple[str, ...] = ("Immune_All_Low",)
    C: float = 0.1
    max_iter: int = 2000
    seed: int = 0


def celltypist_features(data: SingleCellData, models: tuple[str, ...]) -> np.ndarray:
    return np.hstack([celltypist_scores(data, model).to_numpy() for model in models])


class CellTypistStack:
    def __init__(self, config: CellTypistStackConfig):
        self.config = config

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        features = celltypist_features(train, self.config.models)
        self.mean_, self.std_ = features.mean(axis=0), features.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        self.model_ = LogisticRegression(
            C=self.config.C, max_iter=self.config.max_iter, random_state=self.config.seed
        )
        self.model_.fit((features - self.mean_) / self.std_, train.labels())

        target_features = (celltypist_features(target, self.config.models) - self.mean_) / self.std_
        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        probs[:, self.model_.classes_] = self.model_.predict_proba(target_features)
        return probs
