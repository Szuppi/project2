import numpy as np

from codebase.features.markers import select_markers
from codebase.models.deconvolution.wcls import deconvolve


def _mixture(seed: int = 0):
    rng = np.random.default_rng(seed)
    signature = rng.gamma(0.5, 10.0, size=(500, 9))
    truth = rng.dirichlet(np.ones(9))
    y = 4321.0 * signature @ truth
    return signature, truth, y


def test_exact_mixture_is_recovered_without_regularisation():
    signature, truth, y = _mixture()
    estimate = deconvolve(y, signature, np.full(9, 1 / 9), lam=0.0, weights=np.ones(500))
    assert np.allclose(estimate, truth, atol=1e-6)


def test_strong_regularisation_returns_the_prior():
    signature, _, y = _mixture()
    prior = np.random.default_rng(1).dirichlet(np.ones(9))
    estimate = deconvolve(y, signature, prior, lam=1e8, weights=np.ones(500))
    assert np.allclose(estimate, prior, atol=1e-3)


def test_estimate_lies_on_the_simplex():
    signature, _, y = _mixture()
    noisy = y * np.random.default_rng(2).lognormal(0.0, 0.5, size=500)
    estimate = deconvolve(noisy, signature, np.full(9, 1 / 9), lam=0.1, weights=np.ones(500))
    assert np.all(estimate >= 0) and np.isclose(estimate.sum(), 1.0)


def test_exclusive_markers_belong_to_one_type():
    rng = np.random.default_rng(3)
    means = rng.gamma(1.0, 1.0, size=(9, 300))
    stats = {"scores": rng.normal(size=(9, 300)), "means": means}
    genes = select_markers(stats, k=5, fold_change=2.0)
    ordered = np.sort(means[:, genes], axis=0)
    assert np.all((ordered[-1] + 0.01) / (ordered[-2] + 0.01) >= 2.0)
    assert np.all(np.bincount(means[:, genes].argmax(axis=0), minlength=9) <= 5)
