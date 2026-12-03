"""Other rank references, a Brier-fitted tree and fitted mixing weights for the relative expert.

The relative T/NK tree of 2026_12_01_tnk_relative_expert ranks every feature
among the cells of the same sample with clear T or NK marker counts. Here the
same tree is fit (per held-out patient, on the true T and NK cells of the
other four; genes chosen on them) with other features:

- absolute: the values only;
- ranks_only: the ranks only;
- depth: values, and ranks within quartiles of the library size of the
  marker-positive cells (all marker-positive cells for a quartile with fewer
  than 20);
- balance: values, and the mean of the ranks among the marker-positive cells
  at the T end and at the NK end of a module-score axis (lowest and highest
  30 %);
- two_anchors: values and both of these ranks.

brier_tree and brier_tree_patient_balanced fit the NK indicator by a boosted
regression tree (squared error, the Brier score) with the original features,
the second with every training patient weighted equally.

Each expert is calibrated with a temperature fit on the other four folds and
scored in two ways, with the bulk rows fixed to the out-of-fold three-member
bulk ensemble:

- <expert>_instead_w0.3: in place of the relative tree, mixed 30 % into the
  booster split of 2026_12_01_booster_tnk;
- <expert>_added_w<w>: mixed with weight w into the reference cells
  (relative_tree_w0.3); ..._added_held_out_weight takes for each held-out
  patient the w (0 included) with the lowest summed cell Brier score of the
  other four.

shrinkage_global and shrinkage_margin keep the relative tree but fit its
weight per held-out patient: the ridge-shrunk (towards 0.3, clipped to
[0, 0.6]) least-squares weight that moves the booster split's P(NK) towards
the truth on the other four folds, one weight for all cells or one for each
of three bands of the booster's NK share (< 0.2, 0.2-0.8, > 0.8).
"""

from pathlib import Path

import numpy as np
from f1_submission import SubmissionConfig

from codebase.experiments.acceptance import nk_share
from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.experiments.tnk_pipeline import (
    ENSEMBLE_BULK_OOF,
    RELATIVE_EXPERT_OOF,
    RELATIVE_EXPERT_WEIGHT,
    calibrate_by_fold,
    choose_by_cell_brier,
    read_bulk_table,
    reference_cells,
    relative_expert_cells,
    scanvi_from_cache_only,
)
from codebase.features.io import load_bulk, load_single_cell
from codebase.features.modules import MODULE_INDEX, module_scores
from codebase.features.normalise import log_cp10k
from codebase.models.annotation.tnk_expert import (
    MIN_NK_COUNTS,
    MIN_T_COUNTS,
    NK_CELLS,
    NK_MARKERS,
    T_CELLS,
    T_MARKERS,
    TNK,
    patient_effects,
    percentile_ranks,
    replace_tnk_split,
)
from codebase.models.annotation.tnk_variants import (
    brier_tree,
    fold_features,
    patient_balanced_weights,
    relative_tree,
)

FEATURE_SETS = ("absolute", "ranks_only", "depth", "balance", "two_anchors")
BRIER_TREES = ("brier_tree", "brier_tree_patient_balanced")
WEIGHTS = (0.0, 0.15, 0.3, 0.5)
MIN_STRATUM_REFERENCE = 20
NK_SHARE_BANDS = (0.2, 0.8)
SHRINKAGE_CENTRE, SHRINKAGE_MAX = 0.3, 0.6


def anchor_context(sc, expression) -> tuple[np.ndarray, np.ndarray]:
    """Marker-positive cells and a module-score axis from T (low) to NK (high)."""
    names = sc.adata.var_names

    def marker_counts(markers):
        return sc.adata.X[:, [names.get_loc(g) for g in markers]].sum(axis=1).A1

    modules = module_scores(expression, names)
    cytotoxic, nk_receptor, t_cell = (
        modules[:, MODULE_INDEX[name]] for name in ("cytotoxic", "nk_receptor", "t_cell")
    )
    axis = cytotoxic + nk_receptor - t_cell
    anchor = (marker_counts(T_MARKERS) >= MIN_T_COUNTS) | (
        marker_counts(NK_MARKERS) >= MIN_NK_COUNTS
    )
    return anchor, axis


def feature_sets(sc, expression, x: np.ndarray) -> dict[str, np.ndarray]:
    """The feature sets of FEATURE_SETS from tnk_features `x` (values, then ranks)."""
    absolute, relative = np.split(x, 2, axis=1)
    sets = {"absolute": absolute, "ranks_only": relative}
    anchor, axis = anchor_context(sc, expression)
    for mode in ("depth", "balance", "two_anchors"):
        parts = [np.empty_like(absolute) for _ in range(2 if mode == "two_anchors" else 1)]
        for sample in sorted(set(sc.samples)):
            include = sc.samples == sample
            a, values, score = anchor[include], absolute[include], axis[include]
            if mode == "depth":
                depth = values[:, -1]
                cuts = np.quantile(depth[a], [0.25, 0.50, 0.75])
                strata = np.searchsorted(cuts, depth, side="right")
                result = np.empty_like(values)
                for code in np.unique(strata):
                    selected = strata == code
                    reference = a & selected
                    if reference.sum() < MIN_STRATUM_REFERENCE:
                        reference = a
                    result[selected] = percentile_ranks(values, reference)[selected]
                parts[0][include] = result
                continue
            low, high = np.quantile(score[a], [0.30, 0.70])
            low_rank = percentile_ranks(values, a & (score <= low))
            high_rank = percentile_ranks(values, a & (score >= high))
            if mode == "two_anchors":
                parts[0][include], parts[1][include] = low_rank, high_rank
            else:
                parts[0][include] = (low_rank + high_rank) / 2
        sets[mode] = np.column_stack([absolute, *parts])
    return {mode: sets[mode] for mode in FEATURE_SETS}


def experts_out_of_fold(sc, folds, log) -> dict[str, np.ndarray]:
    labels, patients = sc.labels(), sc.patients
    expression = log_cp10k(sc.adata.X)
    effects = patient_effects(expression, labels, patients)
    is_tnk, is_nk = np.isin(labels, TNK), labels == NK_CELLS
    raw = {name: np.empty((len(labels), 2)) for name in (*FEATURE_SETS, *BRIER_TREES)}
    for fold in folds:
        val = fold.val_cells(sc)
        train = ~val & is_tnk
        x = fold_features(sc, expression, effects, patients[train])
        for mode, features in feature_sets(sc, expression, x).items():
            raw[mode][val] = relative_tree(features[train], is_nk[train], features[val])
        raw["brier_tree"][val] = brier_tree(x[train], is_nk[train], x[val])
        raw["brier_tree_patient_balanced"][val] = brier_tree(
            x[train], is_nk[train], x[val], patient_balanced_weights(patients[train])
        )
        log(f"{fold.name}: experts fit")
    return raw


def fitted_weight_cells(sc, folds, booster_split, start, relative, banded: bool):
    """The booster split mixed with `relative` at weights fit on the other folds."""
    labels = sc.labels()
    bands = np.searchsorted(NK_SHARE_BANDS, nk_share(booster_split))
    mass = booster_split[:, TNK].sum(axis=1)
    target = (mass + (labels == NK_CELLS).astype(float) - (labels == T_CELLS)) / 2
    direction = mass * relative[:, 1] - booster_split[:, NK_CELLS]
    offset = target - booster_split[:, NK_CELLS]
    cells, weights = start.copy(), {}
    for fold in folds:
        val = fold.val_cells(sc)
        applied = np.full(val.sum(), SHRINKAGE_CENTRE)
        weights[fold.name] = []
        for band in range(len(NK_SHARE_BANDS) + 1) if banded else (None,):
            use = np.ones(len(bands), dtype=bool) if band is None else bands == band
            train = use & ~val
            d = direction[train]
            ridge = np.square(d).sum() * 0.5
            fitted = np.clip(
                (d @ offset[train] + SHRINKAGE_CENTRE * ridge) / (np.square(d).sum() + ridge),
                0,
                SHRINKAGE_MAX,
            )
            applied[use[val]] = fitted
            weights[fold.name].append(round(fitted, 4))
        cells[val] = replace_tnk_split(booster_split[val], relative[val], applied[:, None])
    return weights, cells


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(6)
    scanvi_from_cache_only()
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    ensemble_bulk = read_bulk_table(ENSEMBLE_BULK_OOF)
    _, booster_split = reference_cells(SubmissionConfig(), sc, folds, sweep.log.info)
    reference = relative_expert_cells(booster_split, sc, folds)

    def record(label: str, settings: dict, cells: np.ndarray) -> None:
        table = score_folds(cells, ensemble_bulk, sc, bulk, folds)
        metrics = summarise_folds(table)
        sweep.record(label, settings, metrics, table)
        sweep.log.info(f"{label}: S {metrics['S_pooled']!r}")

    raw = experts_out_of_fold(sc, folds, sweep.log.info)
    np.savez_compressed(sweep.output_dir / "raw_experts.npz", **raw)
    for name, probs in raw.items():
        expert = calibrate_by_fold(probs, sc, folds)
        record(
            f"{name}_instead_w{RELATIVE_EXPERT_WEIGHT}",
            {"expert": name, "use": "instead", "weight": RELATIVE_EXPERT_WEIGHT},
            replace_tnk_split(booster_split, expert, RELATIVE_EXPERT_WEIGHT),
        )
        options = {w: replace_tnk_split(reference, expert, w) for w in WEIGHTS}
        for w in WEIGHTS[1:]:
            record(f"{name}_added_w{w}", {"expert": name, "use": "added", "weight": w}, options[w])
        choice, cells = choose_by_cell_brier(options, reference, sc, folds)
        record(
            f"{name}_added_held_out_weight",
            {"expert": name, "use": "added", "weight": str(choice)},
            cells,
        )

    with np.load(RELATIVE_EXPERT_OOF) as stored:
        relative = calibrate_by_fold(stored["relative_tree"], sc, folds)
    for banded, label in ((False, "shrinkage_global"), (True, "shrinkage_margin")):
        weights, cells = fitted_weight_cells(sc, folds, booster_split, reference, relative, banded)
        record(label, {"expert": "relative_tree", "use": "fitted", "weight": str(weights)}, cells)
    sweep.summary()


if __name__ == "__main__":
    main()
