"""Brier score of each row and one-hot targets, as in the competition metric."""

import numpy as np

from codebase.features.io import CELL_TYPES


def row_brier(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=float)
    pred = pred / pred.sum(axis=1, keepdims=True)
    return ((pred - target) ** 2).sum(axis=1)


def one_hot(labels: np.ndarray) -> np.ndarray:
    return np.eye(len(CELL_TYPES))[labels]
