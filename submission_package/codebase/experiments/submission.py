from pathlib import Path

import numpy as np
import pandas as pd

from codebase.features.io import CELL_TYPES
from codebase.paths import DATA_DIR


def write_submission(
    cell_ids: list[str],
    cell_probs: np.ndarray,
    bulk_ids: list[str],
    bulk_props: np.ndarray,
    path: Path,
) -> pd.DataFrame:
    """Write a submission file and check it against sample_submission.csv."""
    submission = pd.DataFrame(np.vstack([cell_probs, bulk_props]), columns=CELL_TYPES)
    submission.insert(0, "id", list(cell_ids) + list(bulk_ids))

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    values = submission[CELL_TYPES].to_numpy()
    assert list(submission.columns) == list(sample.columns)
    assert set(submission["id"]) == set(sample["id"]) and not submission["id"].duplicated().any()
    assert np.isfinite(values).all() and (values >= 0).all() and (values.sum(axis=1) > 0).all()

    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False)
    return submission
