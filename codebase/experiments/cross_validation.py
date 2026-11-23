"""Out-of-fold predictions, post-processing and fold-wise scoring.

Annotation models expose `fit_predict(train, target)`, which fits on the labelled
training cells and returns probabilities for the target cells; transductive
models may also use the (unlabelled) target cells during fitting.
Their raw out-of-fold probabilities are cached, because the post-processing
steps (temperature scaling, prior shift) and the bulk models built on top of
them are swept separately and do not require refitting.
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.folds import Fold
from codebase.experiments.metrics import annotation_diagnostics, competition_score
from codebase.experiments.seeding import set_global_seed
from codebase.features.cache import key_config
from codebase.features.io import CELL_TYPES, BulkData, SingleCellData, data_checksums
from codebase.models.annotation.prior_shift import em_prior_shift_per_sample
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
            "config": key_config(config),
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


# Where the EM prior-shift correction sits relative to temperature scaling.
# "before_temperature" runs EM on the raw posteriors, which is what Saerens et
# al. assume, and fits the temperature on the adjusted posteriors afterwards.
PRIOR_SHIFT_MODES = ("none", "after_temperature", "before_temperature")


def _em_by_fold(probs: np.ndarray, oof: OutOfFold, sc: SingleCellData) -> np.ndarray:
    adjusted = np.empty_like(probs)
    for fold_name, train_prior in oof.train_priors.items():
        mask = oof.fold == fold_name
        adjusted[mask] = em_prior_shift_per_sample(probs[mask], sc.samples[mask], train_prior)
    return adjusted


def calibrate_out_of_fold(
    oof: OutOfFold, sc: SingleCellData, prior_shift: str, cross_fit: bool = False
) -> tuple[np.ndarray, float | dict[str, float]]:
    """Post-process the out-of-fold probabilities and return them with the fitted temperature.

    With `cross_fit`, every fold gets a temperature fit only on the other folds,
    which shows how optimistic the pooled temperature is.
    """
    if prior_shift not in PRIOR_SHIFT_MODES:
        raise ValueError(f"unknown prior shift mode {prior_shift!r}")
    labels = sc.labels()
    base = _em_by_fold(oof.probs, oof, sc) if prior_shift == "before_temperature" else oof.probs

    if cross_fit:
        temperature = {
            name: fit_temperature(base[oof.fold != name], labels[oof.fold != name])
            for name in oof.train_priors
        }
    else:
        temperature = fit_temperature(base, labels)

    cells = np.empty_like(base)
    for fold_name in oof.train_priors:
        mask = oof.fold == fold_name
        fold_temperature = temperature[fold_name] if cross_fit else temperature
        cells[mask] = apply_temperature(base[mask], fold_temperature)

    if prior_shift == "after_temperature":
        cells = _em_by_fold(cells, oof, sc)
    return cells, temperature


def postprocess_cells(
    probs: np.ndarray,
    samples: np.ndarray,
    temperature: float,
    train_prior: np.ndarray,
    prior_shift: str,
) -> np.ndarray:
    """The post-processing of `calibrate_out_of_fold` for new cells with a fixed temperature."""
    if prior_shift == "before_temperature":
        probs = em_prior_shift_per_sample(probs, samples, train_prior)
    cells = apply_temperature(probs, temperature)
    if prior_shift == "after_temperature":
        cells = em_prior_shift_per_sample(cells, samples, train_prior)
    return cells


def score_folds(
    cell_probs: np.ndarray,
    bulk_pred: pd.DataFrame,
    sc: SingleCellData,
    bulk: BulkData,
    folds: list[Fold],
) -> pd.DataFrame:
    """Competition score of every fold, with references computed from that fold's training data."""
    labels = sc.labels()
    rows = {}
    for fold in folds:
        val = fold.val_cells(sc)
        val_bulk, train_bulk = fold.val_bulk_ids(bulk), fold.train_bulk_ids(bulk)
        scores = competition_score(
            cell_probs=cell_probs[val],
            cell_labels=labels[val],
            train_cell_frequencies=class_frequencies(labels[~val]),
            bulk_pred=bulk_pred.loc[val_bulk, CELL_TYPES].to_numpy(),
            bulk_true=bulk.proportions.loc[val_bulk].to_numpy(),
            train_bulk_mean=bulk.proportions.loc[train_bulk].mean().to_numpy(),
        )
        scores.update(annotation_diagnostics(cell_probs[val], labels[val]))
        scores["n_cells"] = int(val.sum())
        scores["n_bulk"] = len(val_bulk)
        rows[fold.name] = scores
    return pd.DataFrame.from_dict(rows, orient="index")


def summarise_folds(fold_scores: pd.DataFrame) -> dict[str, float]:
    """Fold means and SDs, plus pooled terms.

    The pooled terms divide the total Brier score over all held-out rows by the
    total reference Brier score (each reference fit on its own training fold).
    A fold holds only 2-4 bulk samples, so its own bulk reference can be tiny
    and the per-fold ratio unstable; the pooled ratio is the closer analogue of
    the Kaggle score, which normalises over all 20 test bulk samples.
    """
    summary = {}
    for column in ["S", "cell_term", "bulk_term", "accuracy", "macro_f1"]:
        summary[f"{column}_mean"] = float(fold_scores[column].mean())
        summary[f"{column}_std"] = float(fold_scores[column].std(ddof=0))

    for block, count in [("cell", "n_cells"), ("bulk", "n_bulk")]:
        weights = fold_scores[count]
        total = (fold_scores[f"{block}_brier"] * weights).sum()
        reference = (fold_scores[f"{block}_reference_brier"] * weights).sum()
        summary[f"{block}_term_pooled"] = float(total / reference)
    summary["S_pooled"] = 0.5 * summary["cell_term_pooled"] + 0.5 * summary["bulk_term_pooled"]
    return summary


def fit_and_predict(
    make_model: Callable[[], object], train: SingleCellData, test: SingleCellData, seed: int
) -> tuple[object, np.ndarray]:
    set_global_seed(seed)
    model = make_model()
    return model, model.fit_predict(train, test)
