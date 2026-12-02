"""Bulk deconvolution from cell probabilities (W-CLS and its ensemble members), and the linear
pool used to blend cell models."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature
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


def blend(probabilities: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Convex combination (linear pool) of probability matrices."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return sum(w * p for w, p in zip(weights, probabilities))
