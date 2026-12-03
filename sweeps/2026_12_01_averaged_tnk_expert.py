"""The relative T/NK expert averaged over left-out patients, and its weight in the T/NK split.

Three experts on the features of tnk_expert.tnk_features, each fit for a
held-out patient on the true T and NK cells of the other four (genes, models
and temperatures exclude the held-out patient):

- tree: the relative T/NK tree of 2026_12_01_tnk_relative_expert;
- bagged: the mean of four such trees, each fit without one more of the four
  training patients, with its genes chosen again (tnk_expert.TnkExpert, the
  expert of the selected submission);
- tree_logreg: the equal mean of the tree and a logistic regression (C 0.03)
  on the standardised features.

The calibrated expert is mixed with weight w into the T/NK split of the
booster split cells of 2026_12_01_booster_tnk (every cell keeps its T + NK
probability and its other types): w = 0 is the booster split, w = 1 replaces
its split. tree and bagged are scored on a grid of weights, tree_logreg at 0.3
and 0.5; <expert>_nested takes for each held-out patient the weight with the
lowest pooled S of the other four folds. The bulk rows are fixed to the
out-of-fold three-member bulk ensemble.

Output in logs/sweep_outputs/2026_12_01_averaged_tnk_expert/:
    raw_experts.npz         raw out-of-fold experts tree, bagged, tree_logreg (columns T, NK)
    bagged_w0.5_cells.npz   cells of bagged at weight 0.5 (probs, obs_names)
"""

from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from f1_submission import SubmissionConfig

from codebase.experiments.cross_validation import (
    out_of_fold_predictions,
    score_folds,
    summarise_folds,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.experiments.tnk_pipeline import (
    ENSEMBLE_BULK_OOF,
    calibrate_by_fold,
    choose_by_other_folds,
    read_bulk_table,
    reference_cells,
    scanvi_from_cache_only,
)
from codebase.features.io import load_bulk, load_single_cell
from codebase.features.normalise import log_cp10k
from codebase.models.annotation.tnk_expert import (
    NK_CELLS,
    TNK,
    TnkExpert,
    TnkExpertConfig,
    patient_effects,
    replace_tnk_split,
)
from codebase.models.annotation.tnk_variants import (
    fold_features,
    relative_tree,
    standardised_logreg,
)

GRID = (0.0, 0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
GRID_EXPERTS = ("tree", "bagged")
TREE_LOGREG_WEIGHTS = (0.3, 0.5)


def experts_out_of_fold(sc, folds, log) -> dict[str, np.ndarray]:
    labels, patients = sc.labels(), sc.patients
    expression = log_cp10k(sc.adata.X)
    effects = patient_effects(expression, labels, patients)
    is_tnk, is_nk = np.isin(labels, TNK), labels == NK_CELLS
    raw = {name: np.empty((len(labels), 2)) for name in ("tree", "tree_logreg")}
    for fold in folds:
        val = fold.val_cells(sc)
        train = ~val & is_tnk
        x = fold_features(sc, expression, effects, patients[train])
        tree = relative_tree(x[train], is_nk[train], x[val])
        raw["tree"][val] = tree
        raw["tree_logreg"][val] = (tree + standardised_logreg(x[train], is_nk[train], x[val])) / 2
        log(f"{fold.name}: tree and logistic regression fit")
    config = TnkExpertConfig()
    bagged = out_of_fold_predictions(
        "tnk_expert", partial(TnkExpert, config), asdict(config), sc, folds, config.seed, log
    ).probs
    return {"tree": raw["tree"], "bagged": bagged[:, TNK], "tree_logreg": raw["tree_logreg"]}


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(6)
    scanvi_from_cache_only()
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    ensemble_bulk = read_bulk_table(ENSEMBLE_BULK_OOF)
    _, booster_split = reference_cells(SubmissionConfig(), sc, folds, sweep.log.info)
    raw = experts_out_of_fold(sc, folds, sweep.log.info)
    np.savez_compressed(sweep.output_dir / "raw_experts.npz", **raw)

    def record(label: str, settings: dict, cells: np.ndarray, table=None) -> None:
        table = score_folds(cells, ensemble_bulk, sc, bulk, folds) if table is None else table
        metrics = summarise_folds(table)
        sweep.record(label, settings, metrics, table)
        sweep.log.info(f"{label}: S {metrics['S_pooled']!r}")

    for name, weights in [
        *((name, GRID) for name in GRID_EXPERTS),
        ("tree_logreg", TREE_LOGREG_WEIGHTS),
    ]:
        expert = calibrate_by_fold(raw[name], sc, folds)
        cells = {w: replace_tnk_split(booster_split, expert, w) for w in weights}
        tables = {w: score_folds(c, ensemble_bulk, sc, bulk, folds) for w, c in cells.items()}
        for w in weights:
            record(f"{name}_w{w}", {"expert": name, "weight": w}, cells[w], tables[w])
        if name in GRID_EXPERTS:
            chosen, nested = choose_by_other_folds(cells, tables, sc, folds)
            record(f"{name}_nested", {"expert": name, "weight": str(chosen)}, nested)
        if name == "bagged":
            np.savez_compressed(
                sweep.output_dir / "bagged_w0.5_cells.npz",
                probs=cells[0.5],
                obs_names=np.asarray(sc.adata.obs_names, dtype=str),
            )
    sweep.summary()


if __name__ == "__main__":
    main()
