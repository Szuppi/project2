"""T vs NK experts on patient-consistent genes and within-sample expression ranks.

The T/NK split of the cells is the weak spot of the annotation: the T and NK
cells of a patient overlap in the marker genes, and the overlap shifts between
patients. The experts here see every feature twice, as its value and as its
percentile rank among the cells of the same sample that have clear T or NK
marker counts (tnk_expert.tnk_features), which removes a shift of a sample as a
whole. The genes are the 75 with the most negative and the 75 with the most
positive consistent NK - T difference across the training patients.

For every held-out patient, each expert is fit on the true T and NK cells of
the other four patients (genes chosen on them too):

- relative_tree: boosted trees;
- boundary_tree: the same with the cells near the T/NK boundary upweighted;
- relative_kernel: a logistic regression on random Fourier features.

The expert's P(T), P(NK) are temperature-scaled with a temperature fit on the
true T and NK cells of the other four folds and mixed into the T/NK split of
the reference cells with weight w (every cell keeps its T + NK probability and
its other types). The reference is the booster split of
2026_12_01_booster_tnk. Weights 0.15, 0.3 and 0.5 are scored; <expert>_nested
takes for each held-out patient the weight (0 included) with the lowest pooled
S of the other four folds. The bulk rows are fixed to the out-of-fold
three-member bulk ensemble.

Output in logs/sweep_outputs/2026_12_01_tnk_relative_expert/:
    raw_experts.npz                 the raw out-of-fold experts (columns T, NK)
    relative_tree_w0.3_cells.npz    cells of relative_tree at weight 0.3 (probs, obs_names)
"""

from pathlib import Path

import numpy as np
from f1_submission import SubmissionConfig

from codebase.experiments.calibration import apply_temperature
from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.experiments.tnk_pipeline import (
    ENSEMBLE_BULK_OOF,
    read_bulk_table,
    reference_cells,
    scanvi_from_cache_only,
)
from codebase.features.io import load_bulk, load_single_cell
from codebase.features.normalise import log_cp10k
from codebase.models.annotation.tnk_expert import (
    NK_CELLS,
    TNK,
    fit_tnk_temperature,
    patient_effects,
    replace_tnk_split,
)
from codebase.models.annotation.tnk_variants import (
    boundary_tree,
    fold_features,
    relative_kernel,
    relative_tree,
)

EXPERTS = ("relative_tree", "boundary_tree", "relative_kernel")
WEIGHTS = (0.0, 0.15, 0.3, 0.5)


def experts_out_of_fold(sc, folds, log) -> dict[str, np.ndarray]:
    labels, patients = sc.labels(), sc.patients
    expression = log_cp10k(sc.adata.X)
    effects = patient_effects(expression, labels, patients)
    is_tnk, is_nk = np.isin(labels, TNK), labels == NK_CELLS
    raw = {name: np.empty((len(labels), 2)) for name in EXPERTS}
    for fold in folds:
        val = fold.val_cells(sc)
        train = ~val & is_tnk
        x = fold_features(sc, expression, effects, patients[train])
        raw["relative_tree"][val] = relative_tree(x[train], is_nk[train], x[val])
        raw["boundary_tree"][val] = boundary_tree(x[train], is_nk[train], patients[train], x[val])
        raw["relative_kernel"][val] = relative_kernel(x[train], is_nk[train], x[val])
        log(f"{fold.name}: experts fit")
    return raw


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(6)
    scanvi_from_cache_only()
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds, labels = leave_one_patient_out(sc), sc.labels()
    is_tnk, is_nk = np.isin(labels, TNK), labels == NK_CELLS
    raw = experts_out_of_fold(sc, folds, sweep.log.info)
    np.savez_compressed(sweep.output_dir / "raw_experts.npz", **raw)
    _, reference = reference_cells(SubmissionConfig(), sc, folds, sweep.log.info)
    ensemble_bulk = read_bulk_table(ENSEMBLE_BULK_OOF)

    def fold_table(cells):
        return score_folds(cells, ensemble_bulk, sc, bulk, folds)

    for name, probs in raw.items():
        mixed = {weight: reference.copy() for weight in WEIGHTS}
        nested, chosen = reference.copy(), {}
        for fold in folds:
            val = fold.val_cells(sc)
            fit = ~val & is_tnk
            expert = apply_temperature(probs, fit_tnk_temperature(probs[fit], is_nk[fit]))
            other_folds = {}
            for weight in WEIGHTS:
                cells = replace_tnk_split(reference, expert, weight)
                mixed[weight][val] = cells[val]
                other_folds[weight] = summarise_folds(fold_table(cells).drop(index=fold.name))[
                    "S_pooled"
                ]
            chosen[fold.name] = min(WEIGHTS, key=other_folds.get)
            nested[val] = mixed[chosen[fold.name]][val]
        for label, weight, cells in [
            *((f"{name}_w{w}", w, mixed[w]) for w in WEIGHTS[1:]),
            (f"{name}_nested", str(chosen), nested),
        ]:
            table = fold_table(cells)
            metrics = summarise_folds(table)
            sweep.record(label, {"expert": name, "weight": weight}, metrics, table)
            sweep.log.info(f"{label}: S {metrics['S_pooled']!r}")
        if name == "relative_tree":
            np.savez_compressed(
                sweep.output_dir / "relative_tree_w0.3_cells.npz",
                probs=mixed[0.3],
                obs_names=np.asarray(sc.adata.obs_names, dtype=str),
            )
    sweep.summary()


if __name__ == "__main__":
    main()
