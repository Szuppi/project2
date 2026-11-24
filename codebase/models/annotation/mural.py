"""A fixed Myofibroblast share for pericyte-like stromal cells, which have no label of their own.

Pericyte-like cells are selected by markers on log-CP10k expression: RGS5 above
a threshold, no LUM and no CFD (so RGS5-positive fibroblasts are left out), and
no PTPRC, PECAM1, VWF or CD3D (immune and endothelial cells and doublets left
out). The training data hold almost none of them (3 cells, 2 labelled
Myofibroblasts), while the test data hold about 300, so the rule cannot be
validated by cross-validation; its effect on the test score depends on how the
test annotation labels these cells.

Within the selected cells, the probability mass on Fibroblasts + Myofibroblasts
is split q : 1 - q between Myofibroblasts and Fibroblasts ("within_stromal"),
or the whole row is replaced by that split ("replace"). Rows of all other cells
are unchanged.
"""

from dataclasses import dataclass

import numpy as np

from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.normalise import log_cp10k

FIB, MYO = CELL_TYPES.index("Fibroblasts"), CELL_TYPES.index("Myofibroblasts")
ABSENT_GENES = ("LUM", "CFD", "PTPRC", "PECAM1", "VWF", "CD3D")


@dataclass
class MuralConfig:
    myofibroblast_share: float = 0.9
    mode: str = "within_stromal"  # or "replace"
    rgs5_min: float = 1.5


def pericyte_gate(data: SingleCellData, rgs5_min: float = 1.5) -> np.ndarray:
    names = list(data.adata.var_names)
    genes = ["RGS5", *ABSENT_GENES]
    expression = log_cp10k(data.adata.X)[:, [names.index(g) for g in genes]].toarray()
    return (expression[:, 0] > rgs5_min) & (expression[:, 1:] == 0).all(axis=1)


def apply_mural_share(cells: np.ndarray, gate: np.ndarray, config: MuralConfig) -> np.ndarray:
    q = config.myofibroblast_share
    out = cells.copy()
    rows = out[gate]
    if config.mode == "within_stromal":
        stromal = rows[:, FIB] + rows[:, MYO]
    elif config.mode == "replace":
        rows[:] = 0.0
        stromal = 1.0
    else:
        raise ValueError(f"unknown mode {config.mode!r}")
    rows[:, MYO] = q * stromal
    rows[:, FIB] = (1 - q) * stromal
    out[gate] = rows
    return out
