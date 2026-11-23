"""Gene lists of the dissociation-induced stress response.

Two lists are available:

- "oflanagan2019": the 509 named genes (of 512) of the core gene set of
  O'Flanagan et al., "Dissociation of solid tumor tissues with cold active
  protease for single-cell RNA-seq minimizes conserved collagenase-associated
  stress responses", Genome Biology 20:210 (2019). These genes go up with
  collagenase digestion at 37 C compared with cold protease digestion, in
  human tumour and patient-derived xenograft samples. The file in
  `resources/` is `data/deliverables/coregene_df-FALSE-v3.csv` of
  github.com/kieranrcampbell/scrnaseq-digestion-paper (commit 893f4d5),
  reduced to symbol, Ensembl id and log fold change; three Ensembl ids
  without a symbol are dropped. 401 of the genes are in our 7,725-gene panel.
- "curated": the 19 immediate-early and heat-shock genes of the "stress"
  module (`modules.GENE_MODULES`), after van den Brink et al., Nat Methods
  14:935 (2017).

`sample_zscored_stress` scores a cell by the mean log-CP10k of the curated
genes and z-scores the score within each sample (mean and SD over all cells
of the sample), because the baseline stress level shifts between samples
(median T-cell score 0.84 in s1, 1.79 in s2). It uses no labels, so it can be
computed on test samples in the same way.
"""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.features.io import SingleCellData
from codebase.features.modules import GENE_MODULES, module_scores
from codebase.features.normalise import log_cp10k

_RESOURCES = Path(__file__).parent / "resources"


@cache
def stress_genes(source: str) -> tuple[str, ...]:
    if source == "oflanagan2019":
        table = pd.read_csv(_RESOURCES / "oflanagan2019_core_genes.csv")
        return tuple(table["gene_symbol"])
    if source == "curated":
        return tuple(GENE_MODULES["stress"])
    raise ValueError(f"unknown stress gene list {source!r}")


def sample_zscored_stress(data: SingleCellData) -> np.ndarray:
    modules = {"stress": GENE_MODULES["stress"]}
    score = module_scores(log_cp10k(data.adata.X), data.adata.var_names, modules)[:, 0]
    zscored = np.zeros_like(score)
    for sample in np.unique(data.samples):
        mask = data.samples == sample
        std = score[mask].std()
        zscored[mask] = (score[mask] - score[mask].mean()) / (std if std > 0 else 1.0)
    return zscored
