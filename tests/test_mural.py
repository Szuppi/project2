import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.models.annotation.mural import (
    FIB,
    MYO,
    MuralConfig,
    apply_mural_share,
    pericyte_gate,
)

GENES = ["RGS5", "LUM", "CFD", "PTPRC", "PECAM1", "VWF", "CD3D", "ACTB"]


def _cells(rows):
    adata = ad.AnnData(sp.csr_matrix(np.array(rows, dtype=np.float32)))
    adata.var_names = GENES
    adata.obs = pd.DataFrame(index=[f"c{i}" for i in range(len(rows))])
    return SingleCellData(adata)


def test_gate_selects_rgs5_cells_without_fibroblast_immune_or_endothelial_genes():
    data = _cells(
        [
            [50, 0, 0, 0, 0, 0, 0, 950],  # pericyte-like
            [50, 5, 0, 0, 0, 0, 0, 945],  # LUM+ fibroblast
            [50, 0, 0, 0, 5, 0, 0, 945],  # PECAM1+ endothelial
            [0, 0, 0, 0, 0, 0, 0, 1000],  # no RGS5
        ]
    )
    assert pericyte_gate(data).tolist() == [True, False, False, False]


def test_within_stromal_split_keeps_other_mass_and_rows_sum_to_one():
    rng = np.random.default_rng(0)
    cells = rng.dirichlet(np.ones(len(CELL_TYPES)), size=4)
    gate = np.array([True, False, True, False])
    out = apply_mural_share(cells, gate, MuralConfig(myofibroblast_share=0.9))
    assert np.allclose(out.sum(axis=1), 1.0)
    assert np.array_equal(out[~gate], cells[~gate])
    stromal = cells[gate][:, FIB] + cells[gate][:, MYO]
    assert np.allclose(out[gate][:, MYO], 0.9 * stromal)
    others = [k for k in range(len(CELL_TYPES)) if k not in (FIB, MYO)]
    assert np.allclose(out[gate][:, others], cells[gate][:, others])


def test_replace_mode_sets_the_fixed_split():
    cells = np.full((2, len(CELL_TYPES)), 1 / len(CELL_TYPES))
    out = apply_mural_share(cells, np.array([True, False]), MuralConfig(0.8, "replace"))
    assert np.isclose(out[0, MYO], 0.8) and np.isclose(out[0, FIB], 0.2)
    assert np.isclose(out[0].sum(), 1.0)
