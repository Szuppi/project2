import numpy as np

from codebase.models.deconvolution.correction import (
    CorrectionConfig,
    RidgeCorrector,
    project_to_simplex,
)
from codebase.models.deconvolution.simulation import cell_count, dirichlet_concentration


def test_simplex_projection():
    values = np.array([[0.2, 0.3, 0.5], [0.9, 0.4, -0.1], [-1.0, -1.0, 0.0]])
    projected = project_to_simplex(values)
    assert np.allclose(projected.sum(axis=1), 1)
    assert (projected >= 0).all()
    assert np.allclose(projected[0], values[0])
    assert np.allclose(projected[1], [0.75, 0.25, 0.0])


def test_cell_count_finds_the_denominator():
    assert cell_count(np.array([1, 2, 4]) / 7) == 7
    assert cell_count(np.array([250, 427, 0]) / 677) == 677


def test_dirichlet_concentration_is_recovered():
    rng = np.random.default_rng(0)
    composition = np.array([0.5, 0.2, 0.2, 0.1])
    draws = rng.dirichlet(30 * composition, size=20000)
    estimate = dirichlet_concentration(draws, np.tile(composition, (len(draws), 1)))
    assert abs(estimate - 30) < 1.5


def test_corrector_removes_a_systematic_shrinkage():
    rng = np.random.default_rng(0)
    truth = rng.dirichlet(np.ones(4) * 5, size=400)
    estimate = 0.7 * truth + 0.3 * 0.25
    groups = np.repeat(np.arange(4), 100)
    corrector = RidgeCorrector(CorrectionConfig()).fit(estimate, truth, truth, groups)
    assert corrector.alpha_ != "none"
    error = ((corrector.predict(estimate, truth) - truth) ** 2).sum(axis=1).mean()
    assert error < 0.1 * ((estimate - truth) ** 2).sum(axis=1).mean()


def test_corrector_falls_back_to_no_correction_on_noise():
    rng = np.random.default_rng(0)
    estimate = rng.dirichlet(np.ones(4) * 50, size=400)
    noise = rng.normal(0, 0.01, estimate.shape)
    truth = estimate + noise - noise.mean(axis=1, keepdims=True)
    groups = np.repeat(np.arange(4), 100)
    prior = rng.dirichlet(np.ones(4), size=400)
    corrector = RidgeCorrector(CorrectionConfig(alphas=[1e-3])).fit(estimate, prior, truth, groups)
    assert corrector.alpha_ == "none"
    assert np.array_equal(corrector.predict(estimate, prior), estimate)
