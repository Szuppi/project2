"""Out-of-fold reference cells of the T/NK and lineage experiments, and helpers to score them.

All cells start from the s1 pipeline: scANVI (15 seeds) and the logistic
regression, each temperature-scaled, pooled 0.8 / 0.2, refined by the group
specialist of f1_submission.SubmissionConfig and temperature-scaled again
(`Downstream`). The references built on it are

- base: the s1 cells;
- booster split: the base cells with the T/NK split of the same pipeline in
  which the gene booster takes the place of the logistic regression; every
  cell keeps its T + NK probability and its other types;
- relative expert: the booster split mixed 30 % with the relative T/NK tree
  of 2026_12_01_tnk_relative_expert.

The experiments score a change of the cells with the bulk rows held fixed to
the out-of-fold predictions of the three-member bulk ensemble
(2026_11_27_bulk_members), so that a score difference measures the cell change
only. Every temperature used for an expert of a held-out patient is fit on the
cells of the other patients.
"""

from dataclasses import asdict
from functools import partial

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import blend_components_out_of_fold
from codebase.experiments.cross_validation import out_of_fold_predictions, summarise_folds
from codebase.experiments.folds import Fold
from codebase.experiments.seed_screen import Downstream, blended
from codebase.features.io import SingleCellData
from codebase.models.annotation.gene_booster import GeneBooster, GeneBoosterConfig
from codebase.models.annotation.scanvi import ScanviAnnotator
from codebase.models.annotation.tnk_expert import (
    NK_CELLS,
    TNK,
    fit_tnk_temperature,
    replace_tnk_split,
)
from codebase.paths import SWEEP_OUTPUT_DIR

ENSEMBLE_BULK_OOF = (
    SWEEP_OUTPUT_DIR / "2026_11_27_bulk_members" / "wcls+trim0.3+learner_x3" / "oof_bulk.csv"
)
WCLS_BULK_OOF = SWEEP_OUTPUT_DIR / "2026_11_27_bulk_members" / "wcls" / "oof_bulk.csv"
RELATIVE_EXPERT_OOF = SWEEP_OUTPUT_DIR / "2026_12_01_tnk_relative_expert" / "raw_experts.npz"
# Written as 0.2 rather than 1 - 0.8, which differs in the last bit and changes the
# temperatures fit on the pool.
SCANVI_WEIGHT, SECOND_WEIGHT = 0.8, 0.2
RELATIVE_EXPERT_WEIGHT = 0.3


def scanvi_from_cache_only() -> None:
    """Turn a scANVI fit into an error, so that a cache miss stops a run instead of training."""

    def forbid(*_):
        raise RuntimeError("a scANVI prediction is not in the cache")

    ScanviAnnotator.fit_predict = forbid


def read_bulk_table(path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def booster_blend_cells(
    config, sc: SingleCellData, folds: list[Fold], shares, log=print
) -> dict[float, np.ndarray]:
    """Out-of-fold cells of the s1 pipeline with a share of the second member's weight boosted.

    For a share h the pool is scANVI, the logistic regression and the gene booster
    with weights 0.8, 0.2 (1 - h) and 0.2 h. `config` is an f1_submission.SubmissionConfig.
    """
    labels = sc.labels()
    members, _ = blend_components_out_of_fold(config.blend, sc, folds, log)
    booster_config = GeneBoosterConfig()
    raw = out_of_fold_predictions(
        "gene_booster",
        partial(GeneBooster, booster_config),
        asdict(booster_config),
        sc,
        folds,
        booster_config.seed,
        log,
    ).probs
    booster = apply_temperature(raw, fit_temperature(raw, labels))
    downstream = Downstream(config, sc, folds)
    pool = [members["scanvi"], members["logreg"], booster]
    return {
        share: downstream(
            blended(
                pool, [SCANVI_WEIGHT, SECOND_WEIGHT * (1 - share), SECOND_WEIGHT * share], labels
            )
        )
        for share in shares
    }


def tnk_split(cells: np.ndarray) -> np.ndarray:
    """The T and NK columns of `cells`, normalised to sum to one."""
    pair = cells[:, TNK]
    return pair / pair.sum(axis=1, keepdims=True)


def reference_cells(
    config, sc: SingleCellData, folds: list[Fold], log=print
) -> tuple[np.ndarray, np.ndarray]:
    """The base cells and the base cells with the booster's T/NK split."""
    cells = booster_blend_cells(config, sc, folds, (0.0, 1.0), log)
    return cells[0.0], replace_tnk_split(cells[0.0], tnk_split(cells[1.0]))


def calibrate_by_fold(
    raw: np.ndarray,
    sc: SingleCellData,
    folds: list[Fold],
    known: np.ndarray | None = None,
    target: np.ndarray | None = None,
) -> np.ndarray:
    """Temperature-scale a two-column expert, each fold with a temperature from the others.

    The temperature minimises the Brier score of the second column against
    `target` over the other folds' cells in `known` (default: the true T and NK
    cells, target NK).
    """
    if known is None:
        labels = sc.labels()
        known, target = np.isin(labels, TNK), labels == NK_CELLS
    calibrated = np.empty_like(raw)
    for fold in folds:
        val = fold.val_cells(sc)
        fit = known & ~val
        calibrated[val] = apply_temperature(raw[val], fit_tnk_temperature(raw[fit], target[fit]))
    return calibrated


def relative_expert_cells(booster_split: np.ndarray, sc: SingleCellData, folds) -> np.ndarray:
    """The booster split mixed with the calibrated relative T/NK tree (weight 0.3)."""
    with np.load(RELATIVE_EXPERT_OOF) as stored:
        raw = stored["relative_tree"]
    expert = calibrate_by_fold(raw, sc, folds)
    return replace_tnk_split(booster_split, expert, RELATIVE_EXPERT_WEIGHT)


def choose_by_other_folds(
    candidates: dict, fold_tables: dict, sc: SingleCellData, folds: list[Fold]
) -> tuple[dict, np.ndarray]:
    """For each fold the candidate with the lowest pooled S of the other folds, and its cells.

    Ties go to the candidate that comes first.
    """
    chosen, cells = {}, np.empty_like(next(iter(candidates.values())))
    for fold in folds:
        chosen[fold.name] = min(
            candidates,
            key=lambda key: summarise_folds(fold_tables[key].drop(index=fold.name))["S_pooled"],
        )
        val = fold.val_cells(sc)
        cells[val] = candidates[chosen[fold.name]][val]
    return chosen, cells


def choose_by_cell_brier(
    candidates: dict, start: np.ndarray, sc: SingleCellData, folds: list[Fold]
) -> tuple[dict, np.ndarray]:
    """For each fold the candidate with the lowest summed cell Brier score of the other folds.

    Rows of a fold take the chosen candidate's rows; `start` gives the shape and
    the rows of cells outside every fold.
    """
    one_hot = np.eye(start.shape[1])[sc.labels()]
    losses = {key: np.square(cells - one_hot).sum(axis=1) for key, cells in candidates.items()}
    chosen, result = {}, start.copy()
    for fold in folds:
        val = fold.val_cells(sc)
        chosen[fold.name] = min(candidates, key=lambda key: losses[key][~val].sum())
        result[val] = candidates[chosen[fold.name]][val]
    return chosen, result
