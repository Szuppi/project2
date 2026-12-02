"""Full-pipeline evaluation: cell probabilities -> bulk deconvolution -> competition score.

Annotation sweeps use this to score cell models on both halves of S with the
bulk model fixed to the best W-CLS configuration of
2026_11_20_wcls_deconvolution, because the own-sample signature depends on
the cell predictions.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import Fold
from codebase.features.io import CELL_TYPES, BulkData, SingleCellData
from codebase.models.deconvolution.learner import LearnerConfig, PseudobulkLearner
from codebase.models.deconvolution.wcls import SignatureDeconvolver, WCLSConfig


@dataclass
class BulkModelConfig:
    signature_source: str = "own_sample"
    n_markers: int | None = None
    fold_change: float | None = None
    wcls: WCLSConfig = field(
        default_factory=lambda: WCLSConfig(lam=0.0, weighting="inverse_variance")
    )
    # Temperature applied to the cell probabilities before they weight the cells of
    # the own-sample signature: 1 keeps them, < 1 sharpens, 0 uses hard labels.
    signature_temperature: float = 1.0
    # Optional ensemble members, averaged with equal weight with the W-CLS
    # estimate: W-CLS with a trimmed-mean gene bias (trim share), and the
    # pseudobulk-trained learner. Both off by default.
    trimmed_bias_member: float | None = None
    learner: LearnerConfig | None = None


def signature_weights(cells: np.ndarray, temperature: float) -> np.ndarray:
    if temperature == 0:
        return np.eye(len(CELL_TYPES))[cells.argmax(axis=1)]
    return apply_temperature(cells, temperature)


def deconvolve_bulks(
    train_sc: SingleCellData,
    train_bulk: BulkData,
    target_sc: SingleCellData,
    target_cells: np.ndarray,
    target_bulk: BulkData,
    config: BulkModelConfig,
) -> pd.DataFrame:
    """Proportions of the target bulks: W-CLS, averaged with the optional members."""
    weights = signature_weights(target_cells, config.signature_temperature)
    deconvolver = SignatureDeconvolver(config.signature_source).fit(train_sc, train_bulk)
    prepared = deconvolver.prepare(target_sc, target_cells, target_bulk, weights)
    members = [deconvolver.predict(prepared, config.n_markers, config.fold_change, config.wcls)]
    if config.trimmed_bias_member is not None:
        trimmed = SignatureDeconvolver(config.signature_source, config.trimmed_bias_member)
        trimmed.fit(train_sc, train_bulk)
        prepared = trimmed.prepare(target_sc, target_cells, target_bulk, weights)
        members.append(trimmed.predict(prepared, config.n_markers, config.fold_change, config.wcls))
    if config.learner is not None:
        learner = PseudobulkLearner(config.learner).fit(
            train_sc, train_bulk, deconvolver, target_sc, target_cells
        )
        members.append(learner.predict(target_bulk))
    ids = members[0].index
    if len(members) == 1:
        return members[0]
    return sum(member.loc[ids] for member in members) / len(members)


def deconvolve_out_of_fold(
    sc: SingleCellData,
    bulk: BulkData,
    folds: list[Fold],
    cells: np.ndarray,
    config: BulkModelConfig,
) -> pd.DataFrame:
    predictions = []
    for fold in folds:
        val = fold.val_cells(sc)
        predictions.append(
            deconvolve_bulks(
                sc.subset(~val),
                bulk.subset(fold.train_bulk_ids(bulk)),
                sc.subset(val),
                cells[val],
                bulk.subset(fold.val_bulk_ids(bulk)),
                config,
            )
        )
    return pd.concat(predictions)


def deconvolve_test(
    sc: SingleCellData,
    bulk: BulkData,
    test_sc: SingleCellData,
    test_cells: np.ndarray,
    test_bulk: BulkData,
    config: BulkModelConfig,
) -> pd.DataFrame:
    prediction = deconvolve_bulks(sc, bulk, test_sc, test_cells, test_bulk, config)
    return prediction.loc[test_bulk.metadata.index]


def score_pipeline(
    sc: SingleCellData,
    bulk: BulkData,
    folds: list[Fold],
    cells: np.ndarray,
    config: BulkModelConfig | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Summary metrics, per-fold scores and bulk predictions for out-of-fold cell probabilities."""
    bulk_pred = deconvolve_out_of_fold(sc, bulk, folds, cells, config or BulkModelConfig())
    fold_scores = score_folds(cells, bulk_pred, sc, bulk, folds)
    return summarise_folds(fold_scores), fold_scores, bulk_pred


def blend(probabilities: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Convex combination (linear pool) of probability matrices."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return sum(w * p for w, p in zip(weights, probabilities))


def calibrated_blend(
    probabilities: list[np.ndarray], weights: list[float], labels: np.ndarray
) -> tuple[np.ndarray, float]:
    """Blend, then refit a temperature, since a linear pool is less confident than its parts."""
    blended = blend(probabilities, weights)
    temperature = fit_temperature(blended, labels)
    return apply_temperature(blended, temperature), temperature
