"""A boosted-tree T vs NK expert on marker genes, mixed into the T/NK split of the s1 cells.

For every held-out patient the expert (tnk_variants.marker_tree) is fit on the
true T and NK cells of the other patients only: boosted trees on the 50 genes
with the highest Wilcoxon score for T and for NK cells. Its out-of-fold
P(T), P(NK) are temperature-scaled with a temperature fit on the true T and NK
cells of the other four folds.

Within the T + NK mass of every s1 cell, the split becomes
(1 - w) * s1 split + w * expert; the other types are unchanged. Weights
w = 0, 0.1 and 0.25 are scored, and marker_tree_nested takes for each held-out
patient the weight with the lowest pooled S of the other four folds. The bulk
rows are fixed to the out-of-fold three-member bulk ensemble, so the
differences measure the cell change only.

Output: logs/sweep_outputs/2026_12_01_tnk_marker_booster/marker_tree_oof.npz
(probs: the raw out-of-fold expert, columns T, NK).
"""

from pathlib import Path

import numpy as np
from f1_submission import SubmissionConfig

from codebase.experiments.calibration import apply_temperature
from codebase.experiments.cell_pipeline import blend_out_of_fold
from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.seed_screen import Downstream
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.experiments.tnk_pipeline import ENSEMBLE_BULK_OOF, read_bulk_table
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.tnk_expert import NK_CELLS, TNK, fit_tnk_temperature
from codebase.models.annotation.tnk_variants import marker_tree

WEIGHTS = (0.0, 0.1, 0.25)


def mixed_split(cells: np.ndarray, expert: np.ndarray, weight: float) -> np.ndarray:
    mass = cells[:, TNK].sum(axis=1, keepdims=True)
    out = cells.copy()
    out[:, TNK] = mass * ((1 - weight) * (cells[:, TNK] / mass) + weight * expert)
    return out


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(4)
    sweep = Sweep(Path(__file__).stem)
    config = SubmissionConfig()
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds, labels = leave_one_patient_out(sc), sc.labels()
    is_tnk, is_nk = np.isin(labels, TNK), labels == NK_CELLS
    base, _ = blend_out_of_fold(config.blend, sc, folds, sweep.log.info)
    cells = Downstream(config, sc, folds)(base)
    ensemble_bulk = read_bulk_table(ENSEMBLE_BULK_OOF)

    raw = np.empty((len(labels), 2))
    for fold in folds:
        val = fold.val_cells(sc)
        raw[val] = marker_tree(sc.subset(~val), sc.subset(val))
        sweep.log.info(f"{fold.name}: marker tree fit")
    np.savez_compressed(sweep.output_dir / "marker_tree_oof.npz", probs=raw)

    candidates = {weight: cells.copy() for weight in WEIGHTS}
    nested, chosen = cells.copy(), {}
    for fold in folds:
        val = fold.val_cells(sc)
        fit = ~val & is_tnk
        expert = apply_temperature(raw, fit_tnk_temperature(raw[fit], is_nk[fit]))
        other_folds = {}
        for weight in WEIGHTS:
            probs = mixed_split(cells, expert, weight)
            candidates[weight][val] = probs[val]
            table = score_folds(probs, ensemble_bulk, sc, bulk, folds).drop(index=fold.name)
            other_folds[weight] = summarise_folds(table)["S_pooled"]
        chosen[fold.name] = min(WEIGHTS, key=other_folds.get)
        nested[val] = candidates[chosen[fold.name]][val]

    for label, weight, probs in [
        *((f"marker_tree_w{w}", w, candidates[w]) for w in WEIGHTS),
        ("marker_tree_nested", str(chosen), nested),
    ]:
        fold_scores = score_folds(probs, ensemble_bulk, sc, bulk, folds)
        metrics = summarise_folds(fold_scores)
        sweep.record(label, {"expert": "marker_tree", "weight": weight}, metrics, fold_scores)
        sweep.log.info(f"{label}: S {metrics['S_pooled']!r}")
    sweep.summary()


if __name__ == "__main__":
    main()
