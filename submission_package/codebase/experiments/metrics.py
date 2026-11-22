"""The competition score and diagnostics for the cell-type annotation.

Each row is scored with the Brier score after rescaling to sum to one. The two
blocks are normalised by the score of a reference that uses no expression data:
the training cell-type frequencies for cells and the mean training proportion
vector for bulk samples. S = 0.5 * cell_term + 0.5 * bulk_term, lower is better.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from codebase.features.io import CELL_TYPES


def row_brier(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=float)
    pred = pred / pred.sum(axis=1, keepdims=True)
    return ((pred - target) ** 2).sum(axis=1)


def one_hot(labels: np.ndarray) -> np.ndarray:
    return np.eye(len(CELL_TYPES))[labels]


def competition_score(
    cell_probs: np.ndarray,
    cell_labels: np.ndarray,
    train_cell_frequencies: np.ndarray,
    bulk_pred: np.ndarray,
    bulk_true: np.ndarray,
    train_bulk_mean: np.ndarray,
) -> dict[str, float]:
    cell_target = one_hot(cell_labels)
    cell_brier = row_brier(cell_probs, cell_target).mean()
    cell_reference = row_brier(
        np.tile(train_cell_frequencies, (len(cell_labels), 1)), cell_target
    ).mean()

    bulk_brier = row_brier(bulk_pred, bulk_true).mean()
    bulk_reference = row_brier(np.tile(train_bulk_mean, (len(bulk_true), 1)), bulk_true).mean()

    cell_term = cell_brier / cell_reference
    bulk_term = bulk_brier / bulk_reference
    return {
        "S": 0.5 * cell_term + 0.5 * bulk_term,
        "cell_term": cell_term,
        "bulk_term": bulk_term,
        "cell_brier": cell_brier,
        "cell_reference_brier": cell_reference,
        "bulk_brier": bulk_brier,
        "bulk_reference_brier": bulk_reference,
    }


def annotation_diagnostics(cell_probs: np.ndarray, cell_labels: np.ndarray) -> dict[str, float]:
    predicted = cell_probs.argmax(axis=1)
    per_class_f1 = f1_score(
        cell_labels, predicted, labels=range(len(CELL_TYPES)), average=None, zero_division=0
    )
    diagnostics = {
        "accuracy": float((predicted == cell_labels).mean()),
        "macro_f1": float(per_class_f1.mean()),
    }
    diagnostics.update({f"f1_{name}": float(f1) for name, f1 in zip(CELL_TYPES, per_class_f1)})
    return diagnostics


def confusion_table(cell_probs: np.ndarray, cell_labels: np.ndarray) -> pd.DataFrame:
    """Rows are true types, columns predicted types (argmax)."""
    matrix = confusion_matrix(cell_labels, cell_probs.argmax(axis=1), labels=range(len(CELL_TYPES)))
    return pd.DataFrame(matrix, index=CELL_TYPES, columns=CELL_TYPES)
