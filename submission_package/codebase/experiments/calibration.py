"""Temperature scaling of predicted probabilities, fit to minimise the Brier score.

Works on probabilities from any model: p_T is proportional to p ** (1 / T).
T > 1 softens over-confident predictions, T < 1 sharpens them.
"""

import numpy as np
from scipy.optimize import minimize_scalar

from codebase.experiments.metrics import one_hot, row_brier

_EPS = 1e-12


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, _EPS, None)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float:
    target = one_hot(labels)

    def loss(log_temperature: float) -> float:
        return row_brier(apply_temperature(probs, np.exp(log_temperature)), target).mean()

    result = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(result.x))
