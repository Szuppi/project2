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
"""

from functools import cache
from pathlib import Path

import pandas as pd

from codebase.features.modules import GENE_MODULES

_RESOURCES = Path(__file__).parent / "resources"


@cache
def stress_genes(source: str) -> tuple[str, ...]:
    if source == "oflanagan2019":
        table = pd.read_csv(_RESOURCES / "oflanagan2019_core_genes.csv")
        return tuple(table["gene_symbol"])
    if source == "curated":
        return tuple(GENE_MODULES["stress"])
    raise ValueError(f"unknown stress gene list {source!r}")
