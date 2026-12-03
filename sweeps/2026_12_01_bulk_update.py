"""Update the bulk ensemble for the better T/NK probabilities of the relative expert.

The out-of-fold bulk rows of the three-member ensemble were computed with the
s1 cells. Two of its members, W-CLS and the trimmed-bias W-CLS, are cheap to
refit, and their own-sample signature and prior depend on the cell
probabilities. For every fold both are refit with the s1 cells and with the
cells of relative_tree_w0.3 (2026_12_01_tnk_relative_expert); the summed change
divided by 3 is the change of the equal-weight ensemble (the learner is kept).

The ensemble rows move by a step s of this change, s = 0, 0.25, 0.5, 1:

- conditional_step<s>: only the NK share within the T + NK proportion moves
  (by the change of NK net of the T + NK change), clipped to the pair's mass;
- full_step<s>: all proportions move, negative values are set to 0 and every
  row is renormalised.

..._nested takes for each held-out patient the step with the lowest pooled S
of the other four folds. All variants are scored with the cells of
relative_tree_w0.3.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from f1_submission import SubmissionConfig

from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import BulkModelConfig, signature_weights
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.experiments.tnk_pipeline import (
    ENSEMBLE_BULK_OOF,
    read_bulk_table,
    reference_cells,
    relative_expert_cells,
    scanvi_from_cache_only,
)
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.tnk_expert import NK_CELLS, T_CELLS, TNK
from codebase.models.deconvolution.wcls import SignatureDeconvolver

STEPS = (0.0, 0.25, 0.5, 1.0)


def ensemble_change(sc, bulk, folds, before: np.ndarray, after: np.ndarray, ids) -> pd.DataFrame:
    """Change of the three-member mean when its W-CLS members see `after` instead of `before`."""
    config = BulkModelConfig()
    output = []
    for fold in folds:
        held = fold.val_cells(sc)
        train_bulk = bulk.subset(fold.train_bulk_ids(bulk))
        val_bulk = bulk.subset(fold.val_bulk_ids(bulk))
        train_sc, val_sc = sc.subset(~held), sc.subset(held)
        changes = []
        for trim in (None, 0.3):
            estimator = SignatureDeconvolver("own_sample", trim).fit(train_sc, train_bulk)
            old, new = [
                estimator.predict(
                    estimator.prepare(val_sc, cells, val_bulk, signature_weights(cells, 1)),
                    config.n_markers,
                    config.fold_change,
                    config.wcls,
                )
                for cells in (before[held], after[held])
            ]
            changes.append(new - old)
        output.append(sum(changes) / 3)
    return pd.concat(output).loc[ids]


def stepped(base: pd.DataFrame, change: pd.DataFrame, step: float, conditional: bool):
    adjusted = base.copy()
    if conditional:
        values, d = base.to_numpy(), change.to_numpy()
        mass = values[:, TNK].sum(axis=1)
        nk_change = d[:, NK_CELLS] - d[:, TNK].sum(axis=1) * values[:, NK_CELLS] / mass
        nk = np.clip(values[:, NK_CELLS] + step * nk_change, 0, mass)
        adjusted.iloc[:, NK_CELLS], adjusted.iloc[:, T_CELLS] = nk, mass - nk
        return adjusted
    result = np.maximum(base + step * change, 0)
    return result.div(result.sum(axis=1), axis=0)


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(6)
    scanvi_from_cache_only()
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    base_cells, booster_split = reference_cells(SubmissionConfig(), sc, folds, sweep.log.info)
    cells = relative_expert_cells(booster_split, sc, folds)
    ensemble = read_bulk_table(ENSEMBLE_BULK_OOF)
    change = ensemble_change(sc, bulk, folds, base_cells, cells, ensemble.index)

    def fold_table(bulk_rows):
        return score_folds(cells, bulk_rows, sc, bulk, folds)

    for conditional in (True, False):
        kind = "conditional" if conditional else "full"
        predictions = {s: stepped(ensemble, change, s, conditional) for s in STEPS}
        tables = {s: fold_table(prediction) for s, prediction in predictions.items()}
        nested, chosen = ensemble.copy(), {}
        for fold in folds:
            chosen[fold.name] = min(
                STEPS, key=lambda s: summarise_folds(tables[s].drop(index=fold.name))["S_pooled"]
            )
            ids = fold.val_bulk_ids(bulk)
            nested.loc[ids] = predictions[chosen[fold.name]].loc[ids]
        for label, step, table in [
            *((f"{kind}_step{s}", s, tables[s]) for s in STEPS),
            (f"{kind}_nested", str(chosen), fold_table(nested)),
        ]:
            metrics = summarise_folds(table)
            sweep.record(label, {"update": kind, "step": step}, metrics, table)
            sweep.log.info(f"{label}: S {metrics['S_pooled']!r}")
    sweep.summary()


if __name__ == "__main__":
    main()
