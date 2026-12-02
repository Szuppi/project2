"""The members of the bulk ensemble, kept apart so that every subset can be scored.

`deconvolve_bulks` in pipeline.py returns the mean of W-CLS and its optional
members (W-CLS with a trimmed-mean gene bias, the pseudobulk learner). Here the
prediction of each member is returned on its own, fit exactly as there, and
`member_mean` averages a subset of them with the same arithmetic, so that the
mean of all members equals the output of `deconvolve_bulks`.
"""

import numpy as np
import pandas as pd

from codebase.experiments.folds import Fold
from codebase.experiments.pipeline import BulkModelConfig, signature_weights
from codebase.features.io import BulkData, SingleCellData
from codebase.models.deconvolution.learner import PseudobulkLearner
from codebase.models.deconvolution.wcls import SignatureDeconvolver

MEMBERS = ("wcls", "trimmed", "learner")


def member_predictions(
    train_sc: SingleCellData,
    train_bulk: BulkData,
    target_sc: SingleCellData,
    target_cells: np.ndarray,
    target_bulk: BulkData,
    config: BulkModelConfig,
) -> dict[str, pd.DataFrame]:
    """Proportions of the target bulks from each member that `config` switches on."""
    weights = signature_weights(target_cells, config.signature_temperature)
    deconvolver = SignatureDeconvolver(config.signature_source).fit(train_sc, train_bulk)
    prepared = deconvolver.prepare(target_sc, target_cells, target_bulk, weights)
    members = {
        "wcls": deconvolver.predict(prepared, config.n_markers, config.fold_change, config.wcls)
    }
    if config.trimmed_bias_member is not None:
        trimmed = SignatureDeconvolver(config.signature_source, config.trimmed_bias_member)
        trimmed.fit(train_sc, train_bulk)
        prepared = trimmed.prepare(target_sc, target_cells, target_bulk, weights)
        members["trimmed"] = trimmed.predict(
            prepared, config.n_markers, config.fold_change, config.wcls
        )
    if config.learner is not None:
        learner = PseudobulkLearner(config.learner).fit(
            train_sc, train_bulk, deconvolver, target_sc, target_cells
        )
        members["learner"] = learner.predict(target_bulk)
    return members


def members_out_of_fold(
    sc: SingleCellData,
    bulk: BulkData,
    folds: list[Fold],
    cells: np.ndarray,
    config: BulkModelConfig,
) -> dict[str, pd.DataFrame]:
    """Out-of-fold bulk proportions of every member, one table of all training bulks each."""
    tables = {}
    for fold in folds:
        val = fold.val_cells(sc)
        predictions = member_predictions(
            sc.subset(~val),
            bulk.subset(fold.train_bulk_ids(bulk)),
            sc.subset(val),
            cells[val],
            bulk.subset(fold.val_bulk_ids(bulk)),
            config,
        )
        for name, table in predictions.items():
            tables.setdefault(name, []).append(table)
    return {name: pd.concat(parts) for name, parts in tables.items()}


def member_mean(tables: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    """Equal-weight mean of the members `names`, in the order of MEMBERS."""
    members = [tables[name] for name in MEMBERS if name in names]
    ids = members[0].index
    if len(members) == 1:
        return members[0]
    return sum(member.loc[ids] for member in members) / len(members)
