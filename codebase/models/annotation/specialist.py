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
optionally, curated module scores and the within-sample z-scored stress
score (`stress.sample_zscored_stress`). The gene features can have the
composition-unexplained mean shift of every sample removed
(`composition_shift.CompositionShift`). Genes can be excluded from the inputs (e.g.
the dissociation-stress genes); module scores are not affected by the exclusion.

With per-cell `weights` in [0, 1], `refine_with_specialist` mixes with
beta * weight instead of beta, so the specialist acts only on the cells of a
gate (weight 1) and leaves the others unchanged (weight 0). `pool="log"`
mixes the two conditionals geometrically instead,
base_cond^(1 - beta) * q^beta renormalised within G, which adds the two
models' log-odds rather than their probabilities.
"""

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression

from codebase.features.cache import cells_fingerprint
from codebase.features.composition_shift import CompositionShift
from codebase.features.genes import GeneScaler, select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.markers import marker_statistics
from codebase.features.modules import module_scores
from codebase.features.normalise import log_cp10k
from codebase.features.stress import sample_zscored_stress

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


def specialist_cache_config(
    config: SpecialistConfig, excluded_genes: tuple[str, ...] = (), stress_feature: bool = False
) -> dict:
    """Prediction-cache config of a GroupSpecialist; the defaults give `asdict(config)`."""
    cache_config = asdict(config)
    if excluded_genes:
        cache_config["excluded_genes"] = list(excluded_genes)
    if stress_feature:
        cache_config["stress_feature"] = True
    return cache_config


class GroupSpecialist:
    def __init__(
        self,
        config: SpecialistConfig,
        excluded_genes: tuple[str, ...] = (),
        stress_feature: bool = False,
        composition_shift: CompositionShift | None = None,
    ):
        self.config = config
        self.excluded_genes = tuple(excluded_genes)
        self.stress_feature = stress_feature
        self.composition_shift = composition_shift

    def _raw_features(
        self, data: SingleCellData, keep: np.ndarray, genes: np.ndarray | None = None
    ) -> np.ndarray:
        """Features of the cells `keep` of `data`; the stress score is z-scored on all of `data`.

        `genes` replaces the log-CP10k of the selected genes of all cells of `data`.
        """
        subset = data.subset(keep)
        normalised = log_cp10k(subset.adata.X)
        blocks = [normalised[:, self.genes_].toarray() if genes is None else genes[keep]]
        if self.config.use_modules:
            blocks.append(module_scores(normalised, subset.adata.var_names))
        if self.stress_feature:
            blocks.append(sample_zscored_stress(data)[keep, None])
        return np.hstack(blocks)

    def _select_genes(self, train: SingleCellData, group_train: SingleCellData) -> np.ndarray:
        n_genes = self.config.n_genes_per_type
        allowed = ~np.isin(train.adata.var_names, self.excluded_genes)
        if n_genes == "all":
            return np.flatnonzero(allowed)
        if n_genes == "hvg":
            hvgs = select_hvgs(train.adata, N_HVG)
            return hvgs[allowed[hvgs]]
        stats = marker_statistics(group_train, self.config.group)
        scores = np.where(allowed, stats["scores"], -np.inf)
        chosen = [np.argsort(-row)[:n_genes] for row in scores]
        return np.unique(np.concatenate(chosen))

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        """Distribution over the group's types for every target cell, in CELL_TYPES columns."""
        group_index = [CELL_TYPES.index(name) for name in self.config.group]
        in_group = np.isin(train.labels(), group_index)
        group_train = train.subset(in_group)

        self.genes_ = self._select_genes(train, group_train)
        train_genes = target_genes = None
        if self.composition_shift is not None:
            train_genes, target_genes = self.composition_shift.gene_blocks(
                train, target, self.genes_
            )

        train_features = self._raw_features(train, in_group, train_genes)
        fingerprint = cells_fingerprint(group_train.adata.obs_names) + str(self.config)
        if self.excluded_genes:
            fingerprint += "excluded" + cells_fingerprint(self.excluded_genes)
        if self.stress_feature:
            fingerprint += "stress"
        if self.composition_shift is not None:
            fingerprint += f"shift{self.composition_shift.gamma:g}"
        self.scaler_ = GeneScaler().fit(train_features, fingerprint)

        self.model_ = LogisticRegression(
            C=self.config.C, max_iter=self.config.max_iter, random_state=self.config.seed
        )
        self.model_.fit(self.scaler_.transform(train_features), group_train.labels())

        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        target_features = self.scaler_.transform(
            self._raw_features(target, np.ones(target.adata.n_obs, dtype=bool), target_genes)
        )
        probs[:, self.model_.classes_] = self.model_.predict_proba(target_features)
        return probs


def refine_with_specialist(
    base: np.ndarray,
    specialist: np.ndarray,
    group: tuple[str, ...],
    beta: float,
    weights: np.ndarray | None = None,
    pool: str = "linear",
) -> np.ndarray:
    index = [CELL_TYPES.index(name) for name in group]
    mass = base[:, index].sum(axis=1, keepdims=True)
    conditional = base[:, index] / np.clip(mass, 1e-12, None)
    mix = beta if weights is None else beta * np.asarray(weights)[:, None]
    if pool == "linear":
        within = (1 - mix) * conditional + mix * specialist[:, index]
    elif pool == "log":
        log_within = (1 - mix) * np.log(np.clip(conditional, 1e-12, None)) + mix * np.log(
            np.clip(specialist[:, index], 1e-12, None)
        )
        within = np.exp(log_within - log_within.max(axis=1, keepdims=True))
        within /= within.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown pool {pool!r}")
    refined = base.copy()
    refined[:, index] = mass * within
    return refined
