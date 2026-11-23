"""Step 3: a specialist classifier for a group of easily confused cell types.

Hierarchical refinement: a base model decides how much probability mass a
cell gets for the group G (e.g. T cells, NK cells and the stress-high
"Myofibroblasts"); a specialist trained only on the training cells of G then
redistributes that mass within G:

    p_new[G] = p_base[G].sum() * ((1 - beta) * p_base[G] / p_base[G].sum() + beta * q[G]),

where q is the specialist's distribution over G. Classes outside G are left
unchanged. The specialist sees genes chosen for G (Wilcoxon one-vs-rest within
G on the training cells), or a gene set without per-type ranking (the highly
variable genes of the base logistic regression, or every gene), and,
optionally, curated module scores.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression

from codebase.features.cache import cells_fingerprint
from codebase.features.genes import GeneScaler, select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.markers import marker_statistics
from codebase.features.modules import module_scores
from codebase.features.normalise import log_cp10k

LYMPHOID_CONFUSION = ("T_cells", "NK_cells", "Myofibroblasts")
N_HVG = 2000  # gene count of the base logistic regression


@dataclass
class SpecialistConfig:
    group: tuple[str, ...] = LYMPHOID_CONFUSION
    # An integer keeps the top genes per type of the group; "hvg" uses the N_HVG
    # highly variable genes of all training cells and "all" every gene.
    n_genes_per_type: int | Literal["hvg", "all"] = 100
    use_modules: bool = True
    C: float = 0.1
    max_iter: int = 2000
    seed: int = 0


class GroupSpecialist:
    def __init__(self, config: SpecialistConfig):
        self.config = config

    def _features(self, data: SingleCellData) -> np.ndarray:
        normalised = log_cp10k(data.adata.X)
        blocks = [normalised[:, self.genes_].toarray()]
        if self.config.use_modules:
            blocks.append(module_scores(normalised, data.adata.var_names))
        return self.scaler_.transform(np.hstack(blocks))

    def _select_genes(self, train: SingleCellData, group_train: SingleCellData) -> np.ndarray:
        n_genes = self.config.n_genes_per_type
        if n_genes == "all":
            return np.arange(train.adata.n_vars)
        if n_genes == "hvg":
            return select_hvgs(train.adata, N_HVG)
        stats = marker_statistics(group_train, self.config.group)
        chosen = [np.argsort(-row)[:n_genes] for row in stats["scores"]]
        return np.unique(np.concatenate(chosen))

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        """Distribution over the group's types for every target cell, in CELL_TYPES columns."""
        group_index = [CELL_TYPES.index(name) for name in self.config.group]
        in_group = np.isin(train.labels(), group_index)
        group_train = train.subset(in_group)

        self.genes_ = self._select_genes(train, group_train)

        normalised = log_cp10k(group_train.adata.X)
        blocks = [normalised[:, self.genes_].toarray()]
        if self.config.use_modules:
            blocks.append(module_scores(normalised, group_train.adata.var_names))
        train_features = np.hstack(blocks)
        fingerprint = cells_fingerprint(group_train.adata.obs_names) + str(self.config)
        self.scaler_ = GeneScaler().fit(train_features, fingerprint)

        self.model_ = LogisticRegression(
            C=self.config.C, max_iter=self.config.max_iter, random_state=self.config.seed
        )
        self.model_.fit(self.scaler_.transform(train_features), group_train.labels())

        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        probs[:, self.model_.classes_] = self.model_.predict_proba(self._features(target))
        return probs


def refine_with_specialist(
    base: np.ndarray, specialist: np.ndarray, group: tuple[str, ...], beta: float
) -> np.ndarray:
    index = [CELL_TYPES.index(name) for name in group]
    mass = base[:, index].sum(axis=1, keepdims=True)
    conditional = base[:, index] / np.clip(mass, 1e-12, None)
    refined = base.copy()
    refined[:, index] = mass * ((1 - beta) * conditional + beta * specialist[:, index])
    return refined
