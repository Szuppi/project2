"""A scANVI specialist for a group of easily confused cell types (T, NK, Myofibroblasts).

Like the logistic-regression `GroupSpecialist`, it only redistributes the
probability mass that the base model gives the group, but the within-group
model is a scANVI fit on a subset of the cells:

- labelled: the training cells of the group's types (all of them);
- unlabelled: the target cells whose base probability for the group exceeds
  `gate_threshold` (the gate), so that the latent space is shaped by the
  target cells the specialist will refine;
- genes: the `scanvi.n_hvg` highly variable genes of the group's training
  cells (`select_hvgs`, batch-aware, as the main scANVI does on all training
  cells; None keeps every gene), or with `genes="markers"` the union of the
  top `n_markers_per_type` Wilcoxon genes per type of the group, the genes
  of the logistic-regression specialist.

Every other scVI/scANVI setting comes from `scanvi` (a `ScanviConfig`). The
output has the within-group distribution in the group's CELL_TYPES columns
for gated target cells and zeros elsewhere; it is combined with
`refine_with_specialist(..., weights=gate)`, so cells outside the gate keep
their base distribution.

The gate is passed in as the barcodes of the gated cells, because it depends
on the base model's (out-of-fold or test) predictions and not on the data
alone; `gated_cells` computes it.
"""

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from codebase.features.cache import cells_fingerprint
from codebase.features.genes import select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.markers import marker_statistics
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig, joint_anndata
from codebase.models.annotation.specialist import LYMPHOID_CONFUSION


@dataclass
class ScanviSpecialistConfig:
    scanvi: ScanviConfig = field(default_factory=lambda: ScanviConfig(n_hvg=2000))
    group: tuple[str, ...] = LYMPHOID_CONFUSION
    genes: Literal["hvg", "markers"] = "hvg"
    n_markers_per_type: int = 50
    gate_threshold: float = 0.5


def gated_cells(base: np.ndarray, barcodes, group: tuple[str, ...], threshold: float) -> np.ndarray:
    """Barcodes of the cells whose base probability for the group exceeds `threshold`."""
    index = [CELL_TYPES.index(name) for name in group]
    return np.asarray(barcodes)[base[:, index].sum(axis=1) > threshold]


def scanvi_specialist_cache_config(config: ScanviSpecialistConfig, gated: np.ndarray) -> dict:
    """Prediction-cache config: the specialist's settings and the cells of its gate."""
    return {**asdict(config), "gate_cells": cells_fingerprint(gated)}


class ScanviGroupSpecialist(ScanviAnnotator):
    transductive = True

    def __init__(self, config: ScanviSpecialistConfig, gated: np.ndarray):
        super().__init__(config.scanvi)
        if config.scanvi.mapping != "joint" or config.scanvi.unlabelled_pool != "target":
            raise ValueError("the scANVI specialist supports the joint fit on the target only")
        self.specialist_config = config
        self.gated = set(map(str, gated))

    def _select_genes(self, group_train: SingleCellData) -> np.ndarray:
        config = self.specialist_config
        if config.genes == "hvg":
            return select_hvgs(group_train.adata, config.scanvi.n_hvg)
        if config.genes == "markers":
            scores = marker_statistics(group_train, config.group)["scores"]
            chosen = [np.argsort(-row)[: config.n_markers_per_type] for row in scores]
            return np.unique(np.concatenate(chosen))
        raise ValueError(f"unknown gene set {config.genes!r}")

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        import scvi

        scvi.settings.seed = self.config.seed
        scvi.settings.dl_num_workers = 0

        group = list(self.specialist_config.group)
        group_index = [CELL_TYPES.index(name) for name in group]
        group_train = train.subset(np.isin(train.labels(), group_index))
        in_gate = np.isin(np.asarray(target.adata.obs_names, dtype=str), list(self.gated))
        probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
        if not in_gate.any():
            return probs

        self.genes_ = self._select_genes(group_train)
        adata = joint_anndata(group_train, target.subset(in_gate), self.genes_, group)
        _, scanvi = self._fit_joint(adata)
        n_train = group_train.adata.n_obs
        gated_index = np.arange(n_train, adata.n_obs)
        within = scanvi.predict(adata, indices=gated_index, soft=True)[group].to_numpy()
        probs[np.ix_(in_gate, group_index)] = within
        return probs
