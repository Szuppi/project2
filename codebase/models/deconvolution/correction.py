"""Pipeline 3: a learned correction of the W-CLS proportions, trained on simulated pseudobulks.

For every simulated bulk we know the true proportions p, the W-CLS estimate
p_hat and the predicted composition p0 of its single-cell sample. A ridge
regression (one output per cell type) learns the error p - p_hat from
[p_hat, p0]; the corrected estimate is projected back onto the simplex.

Residual projections of the W-CLS fit are not used as features: at the NNLS
optimum the weighted residual is orthogonal to the profile of every type with
a positive estimate, so they carry almost no information.

The ridge strength is chosen by leave-one-sample-out over the simulations,
because pseudobulks of the same sample share their cells and their signature
error, and a random split would reward memorising the sample. If no strength
beats the uncorrected estimate in that validation, no correction is applied.
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import Ridge


def project_to_simplex(values: np.ndarray) -> np.ndarray:
    """Euclidean projection of every row onto the probability simplex (Duchi et al. 2008)."""
    values = np.atleast_2d(values)
    ordered = -np.sort(-values, axis=1)
    cumulative = np.cumsum(ordered, axis=1) - 1
    ranks = np.arange(1, values.shape[1] + 1)
    support = ordered - cumulative / ranks > 0
    last = support.shape[1] - 1 - np.argmax(support[:, ::-1], axis=1)
    threshold = cumulative[np.arange(len(values)), last] / (last + 1)
    return np.maximum(values - threshold[:, None], 0.0)


def correction_features(estimate: np.ndarray, prior: np.ndarray) -> np.ndarray:
    return np.hstack([estimate, prior])


@dataclass
class CorrectionConfig:
    alphas: list[float] = field(
        default_factory=lambda: [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    )


class RidgeCorrector:
    def __init__(self, config: CorrectionConfig):
        self.config = config

    def fit(
        self, estimate: np.ndarray, prior: np.ndarray, truth: np.ndarray, groups: np.ndarray
    ) -> "RidgeCorrector":
        features, target = correction_features(estimate, prior), truth - estimate
        self.validation_brier_ = {}
        for alpha in self.config.alphas:
            errors = []
            for group in np.unique(groups):
                held_out = groups == group
                model = Ridge(alpha=alpha).fit(features[~held_out], target[~held_out])
                corrected = project_to_simplex(
                    estimate[held_out] + model.predict(features[held_out])
                )
                errors.append(((corrected - truth[held_out]) ** 2).sum(axis=1))
            self.validation_brier_[alpha] = float(np.concatenate(errors).mean())
        self.validation_brier_["none"] = float(((estimate - truth) ** 2).sum(axis=1).mean())
        self.alpha_ = min(self.validation_brier_, key=self.validation_brier_.get)
        self.model_ = None
        if self.alpha_ != "none":
            self.model_ = Ridge(alpha=self.alpha_).fit(features, target)
        return self

    def predict(self, estimate: np.ndarray, prior: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            return estimate
        delta = self.model_.predict(correction_features(estimate, prior))
        return project_to_simplex(estimate + delta)
