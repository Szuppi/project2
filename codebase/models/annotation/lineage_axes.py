"""Specialists for pairs of confused lineages and a coarse T/NK - Fibroblast - Myofibroblast expert.

Axis specialists. An axis is a pair of groups of cell types (e.g. T + NK vs
Myofibroblasts). Its specialist is the relative tree of tnk_variants, fit on
the training cells of the two groups to tell them apart: the genes are the 75
with the most negative and the 75 with the most positive consistent difference
across the training patients (patients with fewer than 8 cells of either group
are skipped), and every feature is used as its value and as its percentile
rank within the cell's sample. The rank reference is the sample's cells with
at least 3 counts of the marker panel of either group (all cells of a sample
with fewer than 30 such cells). `apply_axis` moves a share `weight` of the way
from a cell's current split between the two groups to the specialist's split,
keeping the summed mass of both groups and the split within each group.

Coarse expert. One boosted tree model over three classes, T + NK,
Fibroblasts and Myofibroblasts, on the genes of the two Myofibroblast axes.
Its features are ranked twice per sample: among the most immune-like and among
the most stromal-like quarter of the cells (by module scores). `apply_coarse`
mixes its three-class split into the cells' mass on these types; the
pericyte-like cells of mural.pericyte_gate keep their probabilities.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier

from codebase.experiments.calibration import apply_temperature
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.modules import MODULE_INDEX, module_scores
from codebase.models.annotation.tnk_expert import (
    NK_CELLS,
    T_CELLS,
    VARIANCE_OFFSET,
    consistent_genes,
    percentile_ranks,
)
from codebase.models.annotation.tnk_variants import relative_tree

GROUPS = {
    "T+NK": (T_CELLS, NK_CELLS),
    **{name: (i,) for i, name in enumerate(CELL_TYPES) if i not in (T_CELLS, NK_CELLS)},
}
PANELS = {
    "T+NK": ("CD3D", "CD3E", "TRAC", "NKG7", "GNLY", "KLRD1"),
    "B_cells": ("MS4A1", "CD79A", "CD37", "CD74", "BANK1"),
    "Plasmablasts": ("MZB1", "JCHAIN", "IGKC", "SDC1", "XBP1"),
    "Myofibroblasts": ("TAGLN", "ACTA2", "MYL9", "RGS5", "FOS", "JUN"),
    "Fibroblasts": ("COL1A1", "COL1A2", "DCN", "LUM", "COL3A1"),
    "Endothelial_cells": ("PECAM1", "VWF", "KDR", "EMCN", "CLDN5", "PLVAP"),
}
AXES = (
    ("T+NK", "Myofibroblasts"),
    ("T+NK", "B_cells"),
    ("Fibroblasts", "Myofibroblasts"),
    ("Endothelial_cells", "Fibroblasts"),
    ("B_cells", "Plasmablasts"),
)
MIN_CELLS_PER_GROUP, N_GENES_PER_SIDE = 8, 75
MIN_PANEL_COUNTS, MIN_RANK_REFERENCE = 3, 30

MYO, FIB = CELL_TYPES.index("Myofibroblasts"), CELL_TYPES.index("Fibroblasts")
COARSE = (GROUPS["T+NK"], (FIB,), (MYO,))
COARSE_TYPES = np.array([j for group in COARSE for j in group])


def memberships(labels: np.ndarray, axis) -> tuple[np.ndarray, np.ndarray]:
    """Cells of either group of the axis, and cells of its second group."""
    first, second = (np.isin(labels, GROUPS[name]) for name in axis)
    return first | second, second


def axis_genes(expression, known: np.ndarray, target: np.ndarray, patients) -> np.ndarray:
    """Genes with the most consistent difference between the two groups among `known` cells."""
    effects = {}
    for patient in sorted(set(patients[known])):
        available = known & (patients == patient)
        x, z = expression[available & ~target], expression[available & target]
        if min(x.shape[0], z.shape[0]) < MIN_CELLS_PER_GROUP:
            continue
        a, b = x.mean(axis=0).A1, z.mean(axis=0).A1
        variance = (
            x.multiply(x).mean(axis=0).A1 + z.multiply(z).mean(axis=0).A1 - a * a - b * b
        ) / 2
        effects[patient] = (b - a) / np.sqrt(np.maximum(variance, 0) + VARIANCE_OFFSET)
    if not effects:
        raise ValueError("no training patient has enough cells of both groups")
    return consistent_genes(effects, set(effects), N_GENES_PER_SIDE)


def lineage_features(sc: SingleCellData, expression, genes: np.ndarray, axis) -> np.ndarray:
    names = sc.adata.var_names
    modules = module_scores(expression, names)
    depth = np.log1p(sc.adata.X.sum(axis=1).A1)
    signals = []
    for name in axis:
        ids = [names.get_loc(g) for g in PANELS[name] if g in names]
        signals.append(sc.adata.X[:, ids].sum(axis=1).A1 >= MIN_PANEL_COUNTS)
    anchor = signals[0] | signals[1]
    values = np.column_stack([expression[:, genes].toarray(), modules, depth])
    ranks = np.empty_like(values)
    for sample in sorted(set(sc.samples)):
        mask = sc.samples == sample
        reference = anchor[mask]
        if reference.sum() < MIN_RANK_REFERENCE:
            reference = np.ones(mask.sum(), dtype=bool)
        ranks[mask] = percentile_ranks(values[mask], reference)
    return np.column_stack((values, ranks))


def fit_axis(
    sc: SingleCellData, expression, train: np.ndarray, target: np.ndarray, axis, test: np.ndarray
) -> np.ndarray:
    """P(first group), P(second group) of the `test` cells from a specialist fit on `train`."""
    genes = axis_genes(expression, train, target, sc.patients)
    x = lineage_features(sc, expression, genes, axis)
    return relative_tree(x[train], target[train], x[test])


def apply_axis(base: np.ndarray, p: np.ndarray, axis, weight) -> np.ndarray:
    left, right = (GROUPS[name] for name in axis)
    old_left = base[:, left].sum(axis=1, keepdims=True)
    old_right = base[:, right].sum(axis=1, keepdims=True)
    change = weight * ((old_left + old_right) * p[:, [0]] - old_left)
    out = base.copy()
    for group, mass, direction in ((left, old_left, change), (right, old_right, -change)):
        fraction = np.divide(
            base[:, group], mass, out=np.full_like(base[:, group], 1 / len(group)), where=mass > 0
        )
        out[:, group] += direction * fraction
    return out


def coarse_classes(sc: SingleCellData, modules: np.ndarray, split: bool = False) -> np.ndarray:
    """0 T + NK, 1 Fibroblasts, 2 Myofibroblasts, -1 other types.

    With `split`, Myofibroblasts whose stromal module score exceeds their T-cell
    score form a class 3 of their own (their probability is added to class 2).
    """
    labels = sc.labels()
    classes = np.full(len(labels), -1)
    for i, group in enumerate(COARSE):
        classes[np.isin(labels, group)] = i
    if split:
        stromal_like = modules[:, MODULE_INDEX["stromal"]] > modules[:, MODULE_INDEX["t_cell"]]
        classes[(classes == 2) & stromal_like] = 3
    return classes


def coarse_genes(sc: SingleCellData, expression, val: np.ndarray) -> np.ndarray:
    """The genes of the two Myofibroblast axes, chosen on the cells outside `val`."""
    chosen = []
    for axis in (AXES[0], AXES[2]):
        known, target = memberships(sc.labels(), axis)
        chosen.append(axis_genes(expression, known & ~val, target, sc.patients))
    return np.unique(np.concatenate(chosen))


def coarse_features(sc: SingleCellData, expression, modules, genes) -> np.ndarray:
    depth = np.log1p(sc.adata.X.sum(axis=1).A1)
    values = np.column_stack([expression[:, genes].toarray(), modules, depth])
    t_cell, cytotoxic, stromal_score = (
        modules[:, MODULE_INDEX[name]] for name in ("t_cell", "cytotoxic", "stromal")
    )
    identity = t_cell + 0.5 * cytotoxic - stromal_score
    immune, stromal = np.empty_like(values), np.empty_like(values)
    for sample in sorted(set(sc.samples)):
        use = sc.samples == sample
        score, x = identity[use], values[use]
        low, high = np.quantile(score, [0.25, 0.75])
        immune[use] = percentile_ranks(x, score >= high)
        stromal[use] = percentile_ranks(x, score <= low)
    return np.column_stack([values, immune, stromal])


def fit_coarse(x: np.ndarray, classes: np.ndarray, train: np.ndarray, x_test) -> np.ndarray:
    model = HistGradientBoostingClassifier(
        max_iter=140,
        learning_rate=0.075,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.5,
        early_stopping=False,
        random_state=0,
    ).fit(x[train], classes[train])
    p = model.predict_proba(x_test)
    if 3 in model.classes_:
        return np.column_stack([p[:, :2], p[:, 2:].sum(axis=1)])
    return p


def coarse_temperature(raw: np.ndarray, classes: np.ndarray) -> float:
    """Temperature with the lowest three-class Brier score."""
    truth = np.eye(3)[classes]

    def loss(log_temperature):
        return np.square(apply_temperature(raw, np.exp(log_temperature)) - truth).sum()

    return np.exp(minimize_scalar(loss, method="bounded", bounds=(-3, 3)).x)


def apply_coarse(base: np.ndarray, p: np.ndarray, weight, protected: np.ndarray) -> np.ndarray:
    out = base.copy()
    total = base[:, COARSE_TYPES].sum(axis=1, keepdims=True)
    for i, group in enumerate(COARSE):
        original = base[:, group]
        conditional = original / original.sum(axis=1, keepdims=True)
        out[:, group] = (1 - weight) * original + weight * total * p[:, [i]] * conditional
    out[protected] = base[protected]
    return out
