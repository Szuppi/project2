"""Variants of the T vs NK expert, fit on the true T and NK cells of the training patients.

The marker tree uses the log-CP10k expression of the 50 genes with the highest
Wilcoxon score for T and for NK cells.

Every function returns the probabilities of the target rows in the columns T, NK.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.markers import marker_statistics
from codebase.features.normalise import log_cp10k
from codebase.models.annotation.tnk_expert import NK_CELLS, TNK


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
