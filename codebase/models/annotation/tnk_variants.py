"""Variants of the T vs NK expert, fit on the true T and NK cells of the training patients.

All but the marker tree use the features of tnk_expert.tnk_features: the
log-CP10k expression of genes with a consistent NK - T difference across the
training patients, the module scores and the log library size, each as its
value and as its percentile rank within the cell's sample. They differ in the
model:

- relative tree: one boosted tree model with the settings of TnkExpertConfig
  (the averaged expert of tnk_expert.py averages five of them);
- boundary tree: the same, with the cells near the T/NK boundary upweighted;
  the weights come from a logistic regression of the other training patients;
- relative kernel: a logistic regression on random Fourier features of an RBF
  kernel;
- standardised logistic regression on the same features;
- Brier tree: a boosted regression tree on the NK indicator, which fits the
  Brier score directly.

The marker tree instead uses the log-CP10k expression of the 50 genes with the
highest Wilcoxon score for T and for NK cells.

Every function returns the probabilities of the target rows in the columns T, NK.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.markers import marker_statistics
from codebase.features.normalise import log_cp10k
from codebase.models.annotation.tnk_expert import (
    NK_CELLS,
    TNK,
    TnkExpertConfig,
    consistent_genes,
    tnk_features,
)

TREE = TnkExpertConfig()


def fold_features(sc: SingleCellData, expression, effects: dict, train_patients) -> np.ndarray:
    """tnk_features of all cells, with the genes chosen on `train_patients` only."""
    genes = consistent_genes(effects, set(train_patients), TREE.n_genes_per_type)
    return tnk_features(sc, expression, genes)


def relative_tree(
    x: np.ndarray, is_nk: np.ndarray, x_target: np.ndarray, sample_weight=None
) -> np.ndarray:
    model = HistGradientBoostingClassifier(
        max_iter=TREE.max_iter,
        learning_rate=TREE.learning_rate,
        max_leaf_nodes=TREE.max_leaf_nodes,
        min_samples_leaf=TREE.min_samples_leaf,
        l2_regularization=TREE.l2_regularization,
        early_stopping=False,
        random_state=TREE.seed,
    )
    return model.fit(x, is_nk, sample_weight=sample_weight).predict_proba(x_target)


def boundary_weights(x: np.ndarray, is_nk: np.ndarray, patients: np.ndarray) -> np.ndarray:
    """Cell weights 0.2 + 3 sqrt(p (1 - p)), with p from the other training patients.

    p is P(NK) of a logistic regression (C 0.03) fit on the other patients'
    standardised features. Within each patient and class the weights are
    rescaled to mean one, which keeps the class totals of every patient.
    """
    weights = np.zeros(len(is_nk))
    scaler = StandardScaler()
    for patient in np.unique(patients):
        val = patients == patient
        train_x = scaler.fit_transform(x[~val])
        classifier = LogisticRegression(C=0.03, max_iter=250).fit(train_x, is_nk[~val])
        p_nk = classifier.predict_proba(scaler.transform(x[val]))[:, 1]
        weights[val] = 0.2 + 3 * np.sqrt(p_nk * (1 - p_nk))
        for label in (False, True):
            group = val & (is_nk == label)
            weights[group] /= weights[group].mean()
    return weights


def boundary_tree(
    x: np.ndarray, is_nk: np.ndarray, patients: np.ndarray, x_target: np.ndarray
) -> np.ndarray:
    return relative_tree(x, is_nk, x_target, boundary_weights(x, is_nk, patients))


def relative_kernel(x: np.ndarray, is_nk: np.ndarray, x_target: np.ndarray) -> np.ndarray:
    """Logistic regression (C 30) on 640 random Fourier features, gamma 0.75 / n_features."""
    scaler = StandardScaler()
    standardised = scaler.fit_transform(x)
    kernel = RBFSampler(gamma=0.75 / standardised.shape[1], n_components=640, random_state=0)
    classifier = LogisticRegression(C=30, max_iter=300).fit(
        kernel.fit_transform(standardised), is_nk
    )
    return classifier.predict_proba(kernel.transform(scaler.transform(x_target)))


def standardised_logreg(x: np.ndarray, is_nk: np.ndarray, x_target: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(x)
    classifier = LogisticRegression(C=0.03, max_iter=2000).fit(scaler.transform(x), is_nk)
    return classifier.predict_proba(scaler.transform(x_target))


def brier_tree(
    x: np.ndarray, is_nk: np.ndarray, x_target: np.ndarray, sample_weight=None
) -> np.ndarray:
    """Boosted regression of the NK indicator (squared error), clipped to [1e-4, 1 - 1e-4]."""
    model = HistGradientBoostingRegressor(
        max_iter=TREE.max_iter,
        learning_rate=TREE.learning_rate,
        max_leaf_nodes=TREE.max_leaf_nodes,
        min_samples_leaf=TREE.min_samples_leaf,
        l2_regularization=TREE.l2_regularization,
        early_stopping=False,
        random_state=TREE.seed,
    ).fit(x, is_nk, sample_weight=sample_weight)
    p_nk = np.clip(model.predict(x_target), 1e-4, 1 - 1e-4)
    return np.column_stack((1 - p_nk, p_nk))


def patient_balanced_weights(patients: np.ndarray) -> np.ndarray:
    """Weights that give every patient the same total weight (mean weight one)."""
    _, groups, counts = np.unique(patients, return_inverse=True, return_counts=True)
    return len(patients) / (len(counts) * counts[groups])


def marker_tree(train: SingleCellData, target: SingleCellData, n_genes: int = 50) -> np.ndarray:
    """Boosted trees on the top Wilcoxon marker genes of T vs NK, fit on the training T/NK cells."""
    labels = train.labels()
    is_tnk = np.isin(labels, TNK)
    tnk = train.subset(is_tnk)
    stats = marker_statistics(tnk, [CELL_TYPES[c] for c in TNK])
    genes = np.unique(np.argsort(-stats["scores"], axis=1)[:, :n_genes])
    model = HistGradientBoostingClassifier(
        max_iter=140,
        learning_rate=0.075,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1,
        early_stopping=False,
        random_state=0,
    ).fit(log_cp10k(tnk.adata.X)[:, genes].toarray(), labels[is_tnk] == NK_CELLS)
    return model.predict_proba(log_cp10k(target.adata.X)[:, genes].toarray())
