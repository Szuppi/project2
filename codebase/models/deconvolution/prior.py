"""Pipeline 1: predict every bulk replicate as the cell-type composition of its sc sample."""

import numpy as np
import pandas as pd

from codebase.features.io import CELL_TYPES


def sample_compositions(cell_probs: np.ndarray, cell_samples: np.ndarray) -> pd.DataFrame:
    """Mean predicted cell-type distribution per sc sample (samples x CELL_TYPES)."""
    frame = pd.DataFrame(cell_probs, columns=CELL_TYPES)
    frame["sample"] = cell_samples
    return frame.groupby("sample")[CELL_TYPES].mean()


def composition_prior(
    cell_probs: np.ndarray, cell_samples: np.ndarray, bulk_metadata: pd.DataFrame
) -> pd.DataFrame:
    """Bulk predictions (bulk ids x CELL_TYPES) from the matching sample's composition."""
    compositions = sample_compositions(cell_probs, cell_samples)
    prediction = compositions.loc[bulk_metadata["sample"].to_numpy()]
    prediction.index = bulk_metadata.index
    return prediction
