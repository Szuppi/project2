"""On-disk cache for fitted feature parameters (HVG lists, scaler statistics, ...).

An entry is keyed by the name of the feature step, its configuration, the
barcodes of the cells it was fit on and the checksums of the input files, so a
cached result can only be reused when all of these are identical.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from codebase.features.io import data_checksums
from codebase.paths import FEATURE_CACHE_DIR


def cells_fingerprint(barcodes) -> str:
    digest = hashlib.sha256()
    for barcode in sorted(map(str, barcodes)):
        digest.update(barcode.encode())
    return digest.hexdigest()


def cache_key(step: str, config: dict, fit_cells: str) -> str:
    payload = json.dumps(
        {"step": step, "config": config, "fit_cells": fit_cells, "data": data_checksums()},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def cached_arrays(
    step: str,
    config: dict,
    fit_cells: str,
    compute: Callable[[], dict[str, np.ndarray]],
    cache_dir: Path = FEATURE_CACHE_DIR,
) -> dict[str, np.ndarray]:
    """Return the arrays produced by `compute`, loading them from disk when possible."""
    entry = cache_dir / step / cache_key(step, config, fit_cells)
    arrays_path = entry / "arrays.npz"
    if arrays_path.exists():
        with np.load(arrays_path, allow_pickle=False) as stored:
            return {name: stored[name] for name in stored.files}

    arrays = compute()
    entry.mkdir(parents=True, exist_ok=True)
    np.savez(arrays_path, **arrays)
    (entry / "config.json").write_text(json.dumps({"step": step, "config": config}, indent=2))
    return arrays
