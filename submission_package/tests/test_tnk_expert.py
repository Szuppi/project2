import numpy as np

from codebase.features.io import CELL_TYPES
from codebase.models.annotation.tnk_expert import (
    TNK,
    consistent_genes,
    fit_tnk_temperature,
    percentile_ranks,
    replace_tnk_split,
)


def _probabilities(n: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.ones(k), size=n)


def test_replacing_the_split_keeps_the_tnk_mass_and_the_other_types():
    base, split = _probabilities(50, len(CELL_TYPES), 0), _probabilities(50, 2, 1)
    others = [i for i in range(len(CELL_TYPES)) if i not in TNK]
    for weight in (0.0, 0.5, 1.0):
        out = replace_tnk_split(base, split, weight)
        assert np.array_equal(out[:, others], base[:, others])
        assert np.allclose(out[:, TNK].sum(axis=1), base[:, TNK].sum(axis=1), atol=1e-14)
    assert np.array_equal(replace_tnk_split(base, split, 0.0), base)
    full = replace_tnk_split(base, split, 1.0)[:, TNK]
    assert np.allclose(full / full.sum(axis=1, keepdims=True), split)


def test_genes_with_opposite_signs_across_patients_are_not_selected():
    effects = {"P1": np.array([-2.0, 3.0, 1.0, 0.0]), "P2": np.array([-2.0, -3.0, 1.0, 0.0])}
    assert consistent_genes(effects, {"P1", "P2"}, 1).tolist() == [0, 2]


def test_ranks_use_only_the_reference_rows():
    values = np.array([[1.0], [2.0], [3.0], [10.0]])
    reference = np.array([True, True, True, False])
    ranks = percentile_ranks(values, reference)[:, 0]
    assert np.allclose(ranks, [0.25, 0.5, 0.75, 0.875])


def test_temperature_softens_overconfident_probabilities():
    rng = np.random.default_rng(2)
    p_nk = rng.uniform(0.05, 0.95, 5000)
    is_nk = rng.random(5000) < p_nk
    sharp = np.column_stack(((1 - p_nk) ** 2, p_nk**2))
    sharp /= sharp.sum(axis=1, keepdims=True)
    assert 1.7 < fit_tnk_temperature(sharp, is_nk) < 2.3
