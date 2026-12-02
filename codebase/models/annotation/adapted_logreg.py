"""The base logistic regression adapted to each target patient with the pipeline's predictions.

Two label-free adaptations, both driven by the current pipeline's
probabilities p for the target cells and fit separately for every target
patient (in cross-validation each fold has one; on the test set the patients
are never pooled):

- soft pseudo-labels: the regression is refit on the training cells plus
  the target cells whose max p is at least `threshold`; a target cell enters
  once per class k with sample weight `weight * p_k` (rows with p_k below
  `min_probability` are dropped), so the target set has a total weight of
  `weight` times its cell count against 1 per training cell;
- composition shift (`features.composition_shift`): before standardisation,
  the composition-unexplained mean offset of every sample is removed with
  strength `shift_gamma`, from training samples (true labels) and target
  samples (mean of p).

The gene scaler is always fit on the training cells only. With pseudo-labels
the regression is first fit on the training cells and then refit from that
solution (warm start), which only shortens the optimisation. With
`weight = 0` and `shift_gamma = 0` the model is the base logistic
regression.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from codebase.features.cache import cells_fingerprint
from codebase.features.composition_shift import CompositionShift
from codebase.features.genes import GeneScaler, select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.normalise import log_cp10k
from codebase.models.annotation.logreg import LogRegConfig


@dataclass
class AdaptationConfig:
    threshold: float = 0.0
    weight: float = 0.0
    min_probability: float = 1e-3
    shift_gamma: float = 0.0


def pseudo_label_rows(
    probs: np.ndarray, threshold: float, weight: float, min_probability: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell index, class and sample weight of every soft pseudo-label row."""
    kept = probs.max(axis=1) >= threshold
    cells, classes = np.nonzero(kept[:, None] & (probs >= min_probability))
    return cells, classes, weight * probs[cells, classes]


class AdaptedLogReg:
    def __init__(
        self, config: LogRegConfig, adaptation: AdaptationConfig, target_probs: pd.DataFrame
    ):
        self.config = config
        self.adaptation = adaptation
        self.target_probs = target_probs

    def _fit_predict_patient(
        self, train: SingleCellData, train_x: np.ndarray, target: SingleCellData
    ) -> np.ndarray:
        adaptation = self.adaptation
        target_x = log_cp10k(target.adata.X)[:, self.genes_].toarray()
        if adaptation.shift_gamma > 0:
            shift = CompositionShift(adaptation.shift_gamma, self.target_probs)
            train_x, target_x = shift.apply(train_x, train, target_x, target)
        fit_cells = cells_fingerprint(train.adata.obs_names) + f"_hvg{self.config.n_hvg}"
        if adaptation.shift_gamma > 0:
            fit_cells += f"_shift{adaptation.shift_gamma:g}"
        scaler = GeneScaler().fit(train_x, fit_cells)
        features, target_features = scaler.transform(train_x), scaler.transform(target_x)

        labels, sample_weight = train.labels(), np.ones(len(features))
        if adaptation.weight > 0:
            probs = self.target_probs.loc[target.adata.obs_names, CELL_TYPES].to_numpy()
            cells, classes, weights = pseudo_label_rows(
                probs, adaptation.threshold, adaptation.weight, adaptation.min_probability
            )
            features = np.vstack([features, target_features[cells]])
            labels = np.concatenate([labels, classes])
            sample_weight = np.concatenate([sample_weight, weights])

        model = LogisticRegression(
            C=self.config.C,
            max_iter=self.config.max_iter,
            random_state=self.config.seed,
            warm_start=True,
        )
        if adaptation.weight > 0:
            model.fit(features[: len(train_x)], train.labels())
        model.fit(features, labels, sample_weight=sample_weight)
        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        probs[:, model.classes_] = model.predict_proba(target_features)
        return probs

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        self.genes_ = select_hvgs(train.adata, self.config.n_hvg)
        train_x = log_cp10k(train.adata.X)[:, self.genes_].toarray()
        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        for patient in np.unique(target.patients):
            mask = target.patients == patient
            probs[mask] = self._fit_predict_patient(train, train_x, target.subset(mask))
        return probs
