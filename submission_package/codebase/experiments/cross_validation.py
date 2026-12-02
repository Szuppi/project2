"""Out-of-fold predictions, their temperature scaling, and fits on all training cells.

Annotation models expose `fit_predict(train, target)`, which fits on the labelled
training cells and returns probabilities for the target cells; transductive
models may also use the (unlabelled) target cells during fitting.
Their raw out-of-fold probabilities are cached, so that the temperature scaling
and the bulk models built on top of them do not require refitting.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.folds import Fold
from codebase.experiments.seeding import set_global_seed
from codebase.features.io import CELL_TYPES, SingleCellData, data_checksums
from codebase.paths import PREDICTION_CACHE_DIR


@dataclass
class OutOfFold:
    probs: np.ndarray  # raw model probabilities, aligned with the training cells
    fold: np.ndarray  # fold name of every cell
    train_priors: dict[str, np.ndarray]  # cell-type frequencies of each fold's training cells


def class_frequencies(labels: np.ndarray) -> np.ndarray:
    return np.bincount(labels, minlength=len(CELL_TYPES)) / len(labels)


def _cache_dir(model_name: str, config: dict, folds: list[Fold], seed: int):
    payload = json.dumps(
        {
            "model": model_name,
            "config": config,
            "folds": [fold.val_patients for fold in folds],
            "seed": seed,
            "data": data_checksums(),
        },
        sort_keys=True,
    )
    return PREDICTION_CACHE_DIR / model_name / hashlib.sha256(payload.encode()).hexdigest()[:16]


def out_of_fold_predictions(
    model_name: str,
    make_model: Callable[[], object],
    config: dict,
    sc: SingleCellData,
    folds: list[Fold],
    seed: int,
    log: Callable[[str], None] = print,
) -> OutOfFold:
    cache_dir = _cache_dir(model_name, config, folds, seed)
    cache_file = cache_dir / "oof.npz"
    labels = sc.labels()
    fold_of_cell = np.empty(sc.adata.n_obs, dtype=object)
    train_priors = {}
    for fold in folds:
        val = fold.val_cells(sc)
        fold_of_cell[val] = fold.name
        train_priors[fold.name] = class_frequencies(labels[~val])

    if cache_file.exists():
        with np.load(cache_file) as stored:
            return OutOfFold(stored["probs"], fold_of_cell, train_priors)

    probs = np.zeros((sc.adata.n_obs, len(CELL_TYPES)))
    for fold in folds:
        val = fold.val_cells(sc)
        set_global_seed(seed)
        probs[val] = make_model().fit_predict(sc.subset(~val), sc.subset(val))
        accuracy = (probs[val].argmax(axis=1) == labels[val]).mean()
        log(f"  fold {fold.name}: raw accuracy {accuracy:.4f}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, probs=probs)
    (cache_dir / "config.json").write_text(
        json.dumps({"model": model_name, "config": config}, indent=2)
    )
    return OutOfFold(probs, fold_of_cell, train_priors)


def calibrate_out_of_fold(oof: OutOfFold, sc: SingleCellData) -> tuple[np.ndarray, float]:
    """Temperature-scaled out-of-fold probabilities and the temperature fit on all of them."""
    temperature = fit_temperature(oof.probs, sc.labels())
    cells = np.empty_like(oof.probs)
    for fold_name in oof.train_priors:
        mask = oof.fold == fold_name
        cells[mask] = apply_temperature(oof.probs[mask], temperature)
    return cells, temperature


def fit_and_predict(
    make_model: Callable[[], object], train: SingleCellData, test: SingleCellData, seed: int
) -> tuple[object, np.ndarray]:
    set_global_seed(seed)
    model = make_model()
    return model, model.fit_predict(train, test)
