"""Curated gene modules and per-cell module scores.

Module scores summarise programmes that separate the classes our models
confuse most: the dissociation-induced immediate-early / heat-shock stress
response (van den Brink et al., Nat Methods 2017), which marks most cells
labelled "Myofibroblasts" here; cytotoxicity and NK receptors versus T-cell
receptor genes for NK vs T cells; and stromal / contractile genes. Genes not
in the 7,725-gene panel are skipped.
"""

import numpy as np
import scipy.sparse as sp

GENE_MODULES = {
    "stress": [
        "FOS", "FOSB", "JUN", "JUNB", "JUND", "IER2", "IER3", "EGR1", "DUSP1", "HSPA1A",
        "HSPA1B", "NR4A1", "ATF3", "ZFP36", "KLF6", "PPP1R15A", "GADD45B", "HSPA8", "DNAJB1",
    ],
    "cytotoxic": ["NKG7", "GNLY", "GZMA", "GZMB", "GZMH", "GZMK", "PRF1", "CST7", "KLRD1", "CTSW"],
    "t_cell": [
        "CD3D", "CD3E", "CD3G", "CD2", "CD5", "CD6", "CD28", "TRAC", "TRBC1", "TRBC2",
        "CD4", "CD8A", "CD8B", "IL7R", "LEF1", "TCF7",
    ],
    "nk_receptor": ["FCGR3A", "KLRC1", "TYROBP", "FCER1G", "XCL1", "XCL2"],
    "stromal": [
        "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "ACTA2", "TAGLN", "MYL9", "RGS5", "PDGFRB",
    ],
}  # fmt: skip
# column of each module in the output of module_scores
MODULE_INDEX = {name: i for i, name in enumerate(GENE_MODULES)}


def module_scores(
    log_expression: sp.spmatrix, gene_names, modules: dict[str, list[str]] = GENE_MODULES
) -> np.ndarray:
    """Mean log-CP10k expression of each module's genes (cells x modules)."""
    position = {gene: i for i, gene in enumerate(gene_names)}
    columns = []
    for genes in modules.values():
        indices = [position[g] for g in genes if g in position]
        columns.append(np.asarray(log_expression[:, indices].mean(axis=1)).ravel())
    return np.column_stack(columns)
