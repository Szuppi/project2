import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.stress import sample_zscored_stress, stress_genes
from codebase.models.annotation.cytotoxic import GATE_CD3, GATE_CYTOTOXIC, gate_weights
from codebase.models.annotation.specialist import refine_with_specialist

GENES = [*GATE_CD3, *GATE_CYTOTOXIC, "ACTB"]


def cells(counts: list[list[int]]) -> SingleCellData:
    adata = ad.AnnData(sp.csr_matrix(np.array(counts, dtype=np.float32)))
    adata.var_names = GENES
    adata.obs_names = [f"c{i}" for i in range(len(counts))]
    return SingleCellData(adata)


def test_hard_gate_needs_cd3_and_two_cytotoxic_genes():
    data = cells(
        [
            [1, 0, 0, 1, 1, 0, 0, 0, 5],  # CD3D + NKG7 + GNLY: inside
            [0, 0, 0, 3, 3, 3, 0, 0, 5],  # no CD3: outside
            [0, 2, 0, 9, 0, 0, 0, 0, 5],  # one cytotoxic gene only: outside
            [0, 0, 1, 0, 0, 0, 1, 1, 5],  # CD3G + PRF1 + GZMB: inside
        ]
    )
    assert np.array_equal(gate_weights(data, "hard"), [1, 0, 0, 1])
    assert np.array_equal(gate_weights(data, "none"), [1, 1, 1, 1])


def test_soft_gate_is_zero_without_cd3_and_grows_with_counts():
    data = cells(
        [
            [0, 0, 0, 5, 5, 0, 0, 0, 1],
            [1, 0, 0, 1, 1, 0, 0, 0, 1],
            [3, 2, 0, 9, 9, 0, 0, 0, 1],
        ]
    )
    weights = gate_weights(data, "soft")
    assert weights[0] == 0
    assert 0 < weights[1] < weights[2] < 1
    assert np.isclose(weights[1], (1 - np.exp(-1)) * (1 - np.exp(-1)))


def test_weighted_refinement_keeps_the_pair_mass_and_ignores_ungated_cells():
    rng = np.random.default_rng(0)
    base = rng.dirichlet(np.ones(len(CELL_TYPES)), size=6)
    specialist = np.zeros_like(base)
    specialist[:, CELL_TYPES.index("NK_cells")] = 1.0
    weights = np.array([0, 1, 0.5, 0, 1, 0.25])
    pair = ("T_cells", "NK_cells")
    refined = refine_with_specialist(base, specialist, pair, 0.4, weights)

    index = [CELL_TYPES.index(name) for name in pair]
    assert np.allclose(refined.sum(axis=1), 1)
    assert np.allclose(refined[:, index].sum(axis=1), base[:, index].sum(axis=1))
    assert np.allclose(refined[weights == 0], base[weights == 0])
    assert np.allclose(
        refined[weights == 1], refine_with_specialist(base, specialist, pair, 0.4)[weights == 1]
    )


def test_unit_weights_equal_the_unweighted_refinement():
    rng = np.random.default_rng(1)
    base = rng.dirichlet(np.ones(len(CELL_TYPES)), size=5)
    specialist = rng.dirichlet(np.ones(len(CELL_TYPES)), size=5)
    group = ("T_cells", "NK_cells", "Myofibroblasts")
    assert np.array_equal(
        refine_with_specialist(base, specialist, group, 0.25, np.ones(5)),
        refine_with_specialist(base, specialist, group, 0.25),
    )


def test_stress_gene_lists():
    oflanagan = stress_genes("oflanagan2019")
    assert len(oflanagan) == 509 and len(set(oflanagan)) == 509
    assert {"FOS", "JUN", "HSPA1A", "DUSP1"} <= set(oflanagan)
    assert not {"GNLY", "KLRD1", "CD3D", "TRAC"} & set(oflanagan)
    assert pd.Series(stress_genes("curated")).is_unique


def test_log_pool_adds_log_odds_and_keeps_the_pair_mass():
    base = np.full((1, len(CELL_TYPES)), 0.05)
    t, nk = CELL_TYPES.index("T_cells"), CELL_TYPES.index("NK_cells")
    base[0, t], base[0, nk] = 0.45, 0.15
    specialist = np.zeros_like(base)
    specialist[0, t], specialist[0, nk] = 0.2, 0.8
    refined = refine_with_specialist(base, specialist, ("T_cells", "NK_cells"), 0.5, pool="log")
    expected_log_odds = 0.5 * np.log(0.15 / 0.45) + 0.5 * np.log(0.8 / 0.2)
    assert np.isclose(np.log(refined[0, nk] / refined[0, t]), expected_log_odds)
    assert np.isclose(refined[0, [t, nk]].sum(), 0.6)
    assert np.allclose(np.delete(refined, [t, nk], axis=1), 0.05)


def test_stress_score_is_zscored_within_each_sample():
    rng = np.random.default_rng(3)
    genes = [*stress_genes("curated")[:4], "ACTB", "CD3D"]
    counts = rng.poisson(3.0, size=(40, len(genes))).astype(np.float32)
    counts[20:, :4] *= 4  # the second sample is more stressed
    adata = ad.AnnData(sp.csr_matrix(counts))
    adata.var_names = genes
    adata.obs_names = [f"c{i}" for i in range(40)]
    adata.obs["sample"] = ["a"] * 20 + ["b"] * 20
    z = sample_zscored_stress(SingleCellData(adata))
    for block in (z[:20], z[20:]):
        assert np.isclose(block.mean(), 0, atol=1e-6) and np.isclose(block.std(), 1)
