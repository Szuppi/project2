"""Specialists for other confused lineage pairs, on top of the relative T/NK expert.

After the T/NK split, the largest remaining cell errors lie between T + NK and
Myofibroblasts, between Fibroblasts and Myofibroblasts and between T + NK and B
cells. The specialists of lineage_axes.py are fit for each held-out patient on
the cells of the other four, as the relative T/NK expert. Their outputs are
temperature-scaled with a temperature fit on the other four folds' cells of
the two groups (the coarse expert: of its three classes).

The reference cells are relative_tree_w0.3 of 2026_12_01_tnk_relative_expert.
The bulk rows are fixed to the out-of-fold three-member bulk ensemble.

1. axis_<first>_vs_<second>_w<w>: one axis specialist moves a share w of the
   way to its split; ..._held_out_weight takes for each held-out patient the w
   (0 included) with the lowest summed cell Brier score of the other four.
2. coarse_w<w>, split_myo_w<w>: the coarse expert mixed in with weight w
   (split_myo trains with two Myofibroblast states, see coarse_classes);
   held-out weights as in 1. myo_pairs adds the changes of the T+NK /
   Myofibroblast (0.3) and Fibroblast / Myofibroblast (0.5) specialists, each
   computed against the reference; myo_pairs_and_tnk_b also the T+NK / B
   change (0.15). Pericyte-like cells keep the reference probabilities.
3. combined_<recipe>: fixed sums of such changes (RECIPES); the temperatures
   of the held-out patient come from specialists fit without it and without
   one more patient, so that no temperature has seen the held-out patient.
   combined_nested_choice takes for each held-out patient the recipe with the
   lowest cell Brier score on the other four, predicted by those inner fits.

Output in logs/sweep_outputs/2026_12_01_lineage_specialists/:
    axes_oof.npz       raw out-of-fold axis specialists, keys 0-4 (index into AXES)
    coarse_oof.npz     raw out-of-fold coarse experts (coarse, split_myo; 3 columns)
    combined_tnk_myo0.3_fib_myo0.5_tnk_b0.3_cells.npz   its cells (probs, obs_names)
"""

from itertools import combinations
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
    calibrate_by_fold,
    choose_by_cell_brier,
    read_bulk_table,
    reference_cells,
    relative_expert_cells,
    scanvi_from_cache_only,
)
from codebase.features.io import load_bulk, load_single_cell
from codebase.features.modules import module_scores
from codebase.features.normalise import log_cp10k
from codebase.models.annotation.lineage_axes import (
    AXES,
    apply_axis,
    apply_coarse,
    coarse_classes,
    coarse_features,
    coarse_genes,
    coarse_temperature,
    fit_axis,
    fit_coarse,
    memberships,
)
from codebase.models.annotation.mural import pericyte_gate
from codebase.models.annotation.tnk_expert import fit_tnk_temperature

WEIGHTS = (0.0, 0.15, 0.3, 0.5)
# Changes summed in a recipe: axis specialists by their index in AXES, and the coarse expert.
RECIPES = {
    "baseline": {},
    "coarse_30": {"coarse": 0.30},
    "coarse_50": {"coarse": 0.50},
    "coarse_50_b": {"coarse": 0.50, "1": 0.15},
    "pairs_low": {"0": 0.15, "2": 0.30},
    "pairs": {"0": 0.30, "2": 0.50},
    "pairs_b": {"0": 0.30, "2": 0.50, "1": 0.15},
    "pairs_b_30": {"0": 0.30, "2": 0.50, "1": 0.30},
    "pairs_tnk_50": {"0": 0.50, "2": 0.30, "1": 0.15},
}
SHORT = {"0": "tnk_myo", "1": "tnk_b", "2": "fib_myo", "coarse": "coarse"}
RECIPE_PARTS = ("0", "1", "2", "coarse")


def axis_name(axis) -> str:
    return "_vs_".join(name.replace("+", "") for name in axis)


def recipe_label(recipe: str) -> str:
    parts = [f"{SHORT[name]}{weight:g}" for name, weight in RECIPES[recipe].items()]
    return "combined_" + ("_".join(parts) or "none")


def apply_recipe(base, probs, protected, recipe):
    """The reference plus the changes of the recipe's parts, each computed against it."""
    result = base.copy()
    for name, weight in RECIPES[recipe].items():
        if name == "coarse":
            adjusted = apply_coarse(base, probs[name], weight, protected)
        else:
            adjusted = apply_axis(base, probs[name], AXES[int(name)], weight)
        result += adjusted - base
    result[protected] = base[protected]
    if result.min() < -1e-12:
        raise ValueError(f"{recipe} produced a negative probability")
    np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-12)
    return result


class LineageExperiment:
    def __init__(self, sc, folds):
        self.sc, self.folds = sc, folds
        self.labels = sc.labels()
        self.expression = log_cp10k(sc.adata.X)
        self.modules = module_scores(self.expression, sc.adata.var_names)
        self.classes = coarse_classes(sc, self.modules)
        self.protected = pericyte_gate(sc)

    def axes_out_of_fold(self, log) -> dict[str, np.ndarray]:
        raw = {}
        for i, axis in enumerate(AXES):
            known, target = memberships(self.labels, axis)
            prediction = np.empty((len(self.labels), 2))
            for fold in self.folds:
                val = fold.val_cells(self.sc)
                prediction[val] = fit_axis(
                    self.sc, self.expression, known & ~val, target, axis, test=val
                )
            raw[str(i)] = prediction
            log(f"{axis_name(axis)}: fit")
        return raw

    def coarse_out_of_fold(self) -> dict[str, np.ndarray]:
        split = coarse_classes(self.sc, self.modules, split=True)
        raw = {name: np.empty((len(self.classes), 3)) for name in ("coarse", "split_myo")}
        for fold in self.folds:
            val = fold.val_cells(self.sc)
            genes = coarse_genes(self.sc, self.expression, val)
            x = coarse_features(self.sc, self.expression, self.modules, genes)
            train = ~val & (self.classes >= 0)
            raw["coarse"][val] = fit_coarse(x, self.classes, train, x[val])
            raw["split_myo"][val] = fit_coarse(x, split, train, x[val])
        return raw

    def calibrated_coarse(self, raw: np.ndarray) -> np.ndarray:
        calibrated = np.empty_like(raw)
        for fold in self.folds:
            val = fold.val_cells(self.sc)
            train = ~val & (self.classes >= 0)
            temperature = coarse_temperature(raw[train], self.classes[train])
            calibrated[val] = apply_temperature(raw[val], temperature)
        return calibrated

    def inner_fits(self, held: tuple) -> tuple[np.ndarray, dict]:
        """Recipe parts fit without the two patients `held`, predicted on their cells."""
        sc, expression = self.sc, self.expression
        val = np.isin(sc.patients, held)
        predictions = {}
        for name in RECIPE_PARTS[:3]:
            axis = AXES[int(name)]
            known, target = memberships(self.labels, axis)
            predictions[name] = fit_axis(sc, expression, known & ~val, target, axis, test=val)
        genes = coarse_genes(sc, expression, val)
        x = coarse_features(sc, expression, self.modules, genes)
        predictions["coarse"] = fit_coarse(x, self.classes, ~val & (self.classes >= 0), x[val])
        return val, predictions

    def temperatures(self, raw: dict, fit: np.ndarray) -> dict:
        values = {}
        for name in RECIPE_PARTS:
            if name == "coarse":
                on = fit & (self.classes >= 0)
                values[name] = coarse_temperature(raw[name][on], self.classes[on])
            else:
                known, target = memberships(self.labels, AXES[int(name)])
                on = fit & known
                values[name] = fit_tnk_temperature(raw[name][on], target[on])
        return values

    def combined(self, reference: np.ndarray, outer: dict, log) -> tuple[dict, dict, np.ndarray]:
        sc, protected = self.sc, self.protected
        masks = {fold.name: fold.val_cells(sc) for fold in self.folds}
        inner = {}
        for held in combinations(sorted(masks), 2):
            inner[held] = self.inner_fits(held)
            log(f"inner fits without {' and '.join(held)}")
        one_hot = np.eye(reference.shape[1])[self.labels]
        fixed = {recipe: reference.copy() for recipe in RECIPES}
        nested, chosen = reference.copy(), {}
        for patient, val in masks.items():
            internal = {name: np.full(values.shape, np.nan) for name, values in outer.items()}
            for other, other_mask in masks.items():
                if other == patient:
                    continue
                held_mask, packet = inner[tuple(sorted((patient, other)))]
                for name, prediction in internal.items():
                    prediction[other_mask] = packet[name][other_mask[held_mask]]
            scales = self.temperatures(internal, ~val)
            inner_probs = {k: apply_temperature(v[~val], scales[k]) for k, v in internal.items()}
            outer_probs = {k: apply_temperature(v[val], scales[k]) for k, v in outer.items()}
            losses = {}
            for recipe, cells in fixed.items():
                p = apply_recipe(reference[~val], inner_probs, protected[~val], recipe)
                losses[recipe] = np.square(p - one_hot[~val]).sum()
                cells[val] = apply_recipe(reference[val], outer_probs, protected[val], recipe)
            chosen[patient] = min(losses, key=losses.get)
            nested[val] = fixed[chosen[patient]][val]
            log(f"{patient}: recipe {chosen[patient]}")
        return fixed, chosen, nested


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(6)
    scanvi_from_cache_only()
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    experiment = LineageExperiment(sc, folds)
    labels, protected = experiment.labels, experiment.protected
    ensemble_bulk = read_bulk_table(ENSEMBLE_BULK_OOF)
    _, booster_split = reference_cells(SubmissionConfig(), sc, folds, sweep.log.info)
    reference = relative_expert_cells(booster_split, sc, folds)

    def record(label: str, settings: dict, cells: np.ndarray) -> None:
        table = score_folds(cells, ensemble_bulk, sc, bulk, folds)
        metrics = summarise_folds(table)
        sweep.record(label, settings, metrics, table)
        sweep.log.info(f"{label}: S {metrics['S_pooled']!r}")

    axes_raw = experiment.axes_out_of_fold(sweep.log.info)
    np.savez_compressed(sweep.output_dir / "axes_oof.npz", **axes_raw)
    axes_probs = {}
    for i, axis in enumerate(AXES):
        known, target = memberships(labels, axis)
        axes_probs[i] = calibrate_by_fold(axes_raw[str(i)], sc, folds, known, target)
        options = {w: apply_axis(reference, axes_probs[i], axis, w) for w in WEIGHTS}
        label = f"axis_{axis_name(axis)}"
        for w in WEIGHTS[1:]:
            record(
                f"{label}_w{w}", {"part": "axis", "axis": " / ".join(axis), "weight": w}, options[w]
            )
        choice, cells = choose_by_cell_brier(options, reference, sc, folds)
        record(
            f"{label}_held_out_weight",
            {"part": "axis", "axis": " / ".join(axis), "weight": str(choice)},
            cells,
        )

    coarse_raw = experiment.coarse_out_of_fold()
    np.savez_compressed(sweep.output_dir / "coarse_oof.npz", **coarse_raw)
    for name, raw in coarse_raw.items():
        calibrated = experiment.calibrated_coarse(raw)
        options = {w: apply_coarse(reference, calibrated, w, protected) for w in WEIGHTS}
        for w in WEIGHTS[1:]:
            record(f"{name}_w{w}", {"part": "coarse", "expert": name, "weight": w}, options[w])
        choice, cells = choose_by_cell_brier(options, reference, sc, folds)
        record(
            f"{name}_held_out_weight",
            {"part": "coarse", "expert": name, "weight": str(choice)},
            cells,
        )

    deltas = [
        apply_axis(reference, axes_probs[i], AXES[i], weight) - reference
        for i, weight in ((0, 0.30), (2, 0.50), (1, 0.15))
    ]
    for n, label in ((2, "myo_pairs"), (3, "myo_pairs_and_tnk_b")):
        cells = reference + sum(deltas[:n])
        cells[protected] = reference[protected]
        np.testing.assert_allclose(cells.sum(axis=1), 1, atol=1e-12)
        if (cells < -1e-12).any():
            raise ValueError(f"{label} left the simplex")
        record(label, {"part": "pairs", "n_pairs": n}, cells)

    outer = {name: axes_raw[name] for name in RECIPE_PARTS[:3]} | {"coarse": coarse_raw["coarse"]}
    fixed, chosen, nested = experiment.combined(reference, outer, sweep.log.info)
    for recipe, cells in fixed.items():
        record(recipe_label(recipe), {"part": "combined", "recipe": str(RECIPES[recipe])}, cells)
    record("combined_nested_choice", {"part": "combined", "recipe": str(chosen)}, nested)
    np.savez_compressed(
        sweep.output_dir / f"{recipe_label('pairs_b_30')}_cells.npz",
        probs=fixed["pairs_b_30"],
        obs_names=np.asarray(sc.adata.obs_names, dtype=str),
    )
    sweep.summary()


if __name__ == "__main__":
    main()
