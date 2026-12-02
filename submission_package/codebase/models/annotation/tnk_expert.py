"""T vs NK expert: boosted trees averaged over training sets that each leave out one patient.

One tree model is fit on the T and NK training cells of all training patients
but one, for every choice of the left-out patient, and their probabilities are
averaged, so that the expert depends less on any single patient.

Every tree model selects its own genes. A gene is scored by its standardised
NK - T difference in mean log-CP10k expression, computed per patient: the
median over the patients times the absolute mean of the signs. The genes with
the lowest (T) and highest (NK) scores are kept. The features are the
expression of these genes, the module scores and the log library size, each as
its value and as its percentile rank within the cell's sample. The ranks are
relative to the sample's cells with clear T or NK marker counts. These are
defined without labels, so the features are computed the same way for
unlabelled cells.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier

from codebase.experiments.calibration import apply_temperature
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.modules import module_scores
from codebase.features.normalise import log_cp10k

T_CELLS, NK_CELLS = CELL_TYPES.index("T_cells"), CELL_TYPES.index("NK_cells")
TNK = [T_CELLS, NK_CELLS]
T_MARKERS, MIN_T_COUNTS = ("CD3D", "CD3E", "TRAC"), 2
NK_MARKERS, MIN_NK_COUNTS = ("GNLY", "NKG7", "PRF1", "KLRD1"), 6
VARIANCE_OFFSET = 0.05  # keeps the differences of rarely expressed genes small


@dataclass
class TnkExpertConfig:
    n_genes_per_type: int = 75
    max_iter: int = 170
    learning_rate: float = 0.07
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 30
    l2_regularization: float = 1.5
    seed: int = 0


def patient_effects(
    expression: sp.spmatrix, labels: np.ndarray, patients: np.ndarray
) -> dict[str, np.ndarray]:
    """Standardised NK - T difference of every gene, for each patient."""
    effects = {}
    for patient in np.unique(patients):
        t = expression[(patients == patient) & (labels == T_CELLS)]
        nk = expression[(patients == patient) & (labels == NK_CELLS)]
        mean_t, mean_nk = t.mean(axis=0).A1, nk.mean(axis=0).A1
        variance = (
            t.multiply(t).mean(axis=0).A1 - mean_t**2 + nk.multiply(nk).mean(axis=0).A1 - mean_nk**2
        ) / 2
        effects[patient] = (mean_nk - mean_t) / np.sqrt(np.maximum(variance, 0) + VARIANCE_OFFSET)
    return effects


def consistent_genes(effects: dict[str, np.ndarray], patients, n_per_type: int) -> np.ndarray:
    """Genes with the strongest T (first) and NK differences that agree across `patients`."""
    by_patient = np.stack([effects[p] for p in sorted(patients)])
    scores = np.median(by_patient, axis=0) * np.abs(np.sign(by_patient).mean(axis=0))
    order = np.argsort(scores, kind="stable")
    return np.concatenate([order[:n_per_type], order[-n_per_type:]])


def percentile_ranks(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Mid-rank of every value among the rows `reference` of its column, scaled to (0, 1)."""
    out = np.empty_like(values)
    for j in range(values.shape[1]):
        ordered = np.sort(values[reference, j])
        left = np.searchsorted(ordered, values[:, j], side="left")
        right = np.searchsorted(ordered, values[:, j], side="right")
        out[:, j] = (left + right + 1) / (2 * (len(ordered) + 1))
    return out


def tnk_features(data: SingleCellData, expression: sp.spmatrix, genes: np.ndarray) -> np.ndarray:
    """Gene expression, module scores and log library size, then their within-sample ranks."""
    names = data.adata.var_names
    counts = data.adata.X
    values = np.column_stack(
        (
            expression[:, genes].toarray(),
            module_scores(expression, names),
            np.log1p(counts.sum(axis=1).A1),
        )
    )

    def marker_counts(markers):
        return counts[:, [names.get_loc(gene) for gene in markers]].sum(axis=1).A1

    reference = (marker_counts(T_MARKERS) >= MIN_T_COUNTS) | (
        marker_counts(NK_MARKERS) >= MIN_NK_COUNTS
    )
    ranks = np.empty_like(values)
    for sample in np.unique(data.samples):
        mask = data.samples == sample
        ranks[mask] = percentile_ranks(values[mask], reference[mask])
    return np.column_stack((values, ranks))


class TnkExpert:
    def __init__(self, config: TnkExpertConfig):
        self.config = config

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        """T vs NK distribution of every target cell, in CELL_TYPES columns."""
        config = self.config
        expression, target_expression = log_cp10k(train.adata.X), log_cp10k(target.adata.X)
        labels, patients = train.labels(), train.patients
        effects = patient_effects(expression, labels, patients)
        is_tnk = np.isin(labels, TNK)
        members = []
        for left_out in sorted(set(patients)):
            genes = consistent_genes(effects, set(patients) - {left_out}, config.n_genes_per_type)
            rows = is_tnk & (patients != left_out)
            model = HistGradientBoostingClassifier(
                max_iter=config.max_iter,
                learning_rate=config.learning_rate,
                max_leaf_nodes=config.max_leaf_nodes,
                min_samples_leaf=config.min_samples_leaf,
                l2_regularization=config.l2_regularization,
                early_stopping=False,
                random_state=config.seed,
            ).fit(tnk_features(train, expression, genes)[rows], labels[rows] == NK_CELLS)
            members.append(model.predict_proba(tnk_features(target, target_expression, genes)))
        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        probs[:, TNK] = np.mean(members, axis=0)
        return probs


def fit_tnk_temperature(probs: np.ndarray, is_nk: np.ndarray) -> float:
    """Temperature with the lowest Brier score of P(NK); `probs` has the columns T, NK."""

    def loss(log_temperature: float) -> float:
        p_nk = apply_temperature(probs, np.exp(log_temperature))[:, 1]
        return np.square(p_nk - is_nk).mean()

    result = minimize_scalar(loss, bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(result.x))


def replace_tnk_split(base: np.ndarray, split: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """Mix the T/NK split of `base` with `split` (columns T, NK; rows sum to one).

    Each cell keeps its T + NK probability and the probabilities of the other types.
    """
    mass = base[:, TNK].sum(axis=1, keepdims=True)
    out = base.copy()
    out[:, TNK] = (1 - weight) * base[:, TNK] + weight * mass * split
    return out
