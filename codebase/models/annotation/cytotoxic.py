"""NK vs T cells among CD3+ cytotoxic cells.

The largest single error of the blend is NK vs T among cells that express a
CD3 gene and cytotoxic effector genes (CD8+ effector T cells, NKT-like cells
and NK cells with CD3 transcripts). This specialist is trained only on the
T and NK training cells of that gate and redistributes the T + NK mass of
the gated cells with `refine_with_specialist(..., weights=gate)`.

The gate uses raw counts, so it applies to test cells as well:

- "hard": a CD3 gene (CD3D, CD3E, CD3G) is detected and at least two of
  NKG7, GNLY, KLRD1, PRF1 and GZMB are detected (weight 1, otherwise 0);
- "soft": (1 - exp(-u_CD3)) * (1 - exp(-u_cyt / 2)), with u the summed UMI
  counts of the CD3 genes and of the five cytotoxic genes; a cell with a
  single CD3 count gets weight 0.63, one with five or more counts close to 1;
- "none": every cell (weight 1); the specialist is then a T vs NK model on
  all T and NK training cells.

With the soft gate, the gate weight is also the training cells' sample
weight. Features are the top Wilcoxon genes per type (T vs NK, ranked on the
fold's gated training cells only) and, optionally, two identity modules: the
CD3/TCR complex and co-receptors against NK receptors and the Fc receptor
signalling chain. Of the NK markers commonly listed (e.g. PanglaoDB, NK
cell), KLRF1, NCR1, NCAM1, SH2D1B, FGFBP2, CX3CR1, TBX21, EOMES and the KIR
genes are not in the panel and are left out.
TRDC is left out of both modules because NK cells transcribe it as well; it
can still enter through the ranked genes. The decision scores of pretrained
CellTypist models can be added as further features (`celltypist_models`), and
so can the within-sample z-scored stress score (`stress_feature`). The gene
features can have the composition-unexplained mean shift of every sample
removed (`composition_shift.CompositionShift`, a constructor argument).
"""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression

from codebase.features.cache import cells_fingerprint
from codebase.features.composition_shift import CompositionShift
from codebase.features.genes import GeneScaler
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.markers import marker_statistics
from codebase.features.modules import module_scores
from codebase.features.normalise import log_cp10k
from codebase.features.stress import sample_zscored_stress
from codebase.models.annotation.celltypist_stack import celltypist_features

NK_T = ("T_cells", "NK_cells")
GATE_CD3 = ("CD3D", "CD3E", "CD3G")
GATE_CYTOTOXIC = ("NKG7", "GNLY", "KLRD1", "PRF1", "GZMB")
IDENTITY_MODULES = {
    "t_identity": ["CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2", "CD2", "CD5", "CD6", "CD28"],
    "nk_identity": ["KLRD1", "KLRC1", "FCER1G", "TYROBP", "NCR3", "FCGR3A"],
}


def _gene_counts(data: SingleCellData, genes: tuple[str, ...]) -> np.ndarray:
    index = [data.adata.var_names.get_loc(gene) for gene in genes]
    columns = data.adata.X[:, index]
    return columns.toarray() if hasattr(columns, "toarray") else np.asarray(columns)


def gate_weights(data: SingleCellData, gate: str) -> np.ndarray:
    """Per-cell gate weight in [0, 1]."""
    if gate == "none":
        return np.ones(data.adata.n_obs)
    cd3, cytotoxic = _gene_counts(data, GATE_CD3), _gene_counts(data, GATE_CYTOTOXIC)
    if gate == "hard":
        inside = (cd3.sum(axis=1) > 0) & ((cytotoxic > 0).sum(axis=1) >= 2)
        return inside.astype(float)
    if gate == "soft":
        return (1 - np.exp(-cd3.sum(axis=1))) * (1 - np.exp(-cytotoxic.sum(axis=1) / 2))
    raise ValueError(f"unknown gate {gate!r}")


@dataclass
class CytotoxicConfig:
    gate: Literal["hard", "soft", "none"] = "hard"
    n_genes_per_type: int = 50
    use_modules: bool = False
    C: float = 0.01
    excluded_genes: tuple[str, ...] = field(default=())
    celltypist_models: tuple[str, ...] = field(default=())
    stress_feature: bool = False
    max_iter: int = 2000
    seed: int = 0


class CytotoxicSpecialist:
    def __init__(self, config: CytotoxicConfig, composition_shift: CompositionShift | None = None):
        self.config = config
        self.composition_shift = composition_shift

    def _raw_features(
        self, data: SingleCellData, stress: np.ndarray, genes: np.ndarray | None = None
    ) -> np.ndarray:
        normalised = log_cp10k(data.adata.X)
        blocks = [normalised[:, self.genes_].toarray() if genes is None else genes]
        if self.config.use_modules:
            blocks.append(module_scores(normalised, data.adata.var_names, IDENTITY_MODULES))
        if self.config.celltypist_models:
            blocks.append(celltypist_features(data, self.config.celltypist_models))
        if self.config.stress_feature:
            blocks.append(stress[:, None])
        return np.hstack(blocks)

    def _stress(self, data: SingleCellData) -> np.ndarray | None:
        return sample_zscored_stress(data) if self.config.stress_feature else None

    def _select_genes(self, ranked: SingleCellData) -> np.ndarray:
        allowed = ~np.isin(ranked.adata.var_names, self.config.excluded_genes)
        stats = marker_statistics(ranked, NK_T)
        scores = np.where(allowed, stats["scores"], -np.inf)
        chosen = [np.argsort(-row)[: self.config.n_genes_per_type] for row in scores]
        return np.unique(np.concatenate(chosen))

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        """T vs NK distribution for every target cell, in CELL_TYPES columns."""
        pair = [CELL_TYPES.index(name) for name in NK_T]
        weights = gate_weights(train, self.config.gate)
        selected = np.isin(train.labels(), pair) & (weights > 0)
        pair_train = train.subset(selected)

        self.genes_ = self._select_genes(pair_train)
        train_genes = target_genes = None
        if self.composition_shift is not None:
            train_genes, target_genes = self.composition_shift.gene_blocks(
                train, target, self.genes_
            )
            train_genes = train_genes[selected]
        stress = self._stress(train)
        train_features = self._raw_features(
            pair_train, None if stress is None else stress[selected], train_genes
        )
        fingerprint = cells_fingerprint(pair_train.adata.obs_names) + str(self.config)
        if self.composition_shift is not None:
            fingerprint += f"shift{self.composition_shift.gamma:g}"
        self.scaler_ = GeneScaler().fit(train_features, fingerprint)

        self.model_ = LogisticRegression(
            C=self.config.C, max_iter=self.config.max_iter, random_state=self.config.seed
        )
        self.model_.fit(
            self.scaler_.transform(train_features),
            pair_train.labels(),
            sample_weight=weights[selected],
        )

        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        target_features = self.scaler_.transform(
            self._raw_features(target, self._stress(target), target_genes)
        )
        probs[:, self.model_.classes_] = self.model_.predict_proba(target_features)
        return probs
