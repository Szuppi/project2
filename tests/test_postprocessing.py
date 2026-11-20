import numpy as np

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.metrics import competition_score, row_brier
from codebase.models.annotation.prior_shift import adjust_to_priors, em_prior_shift


def test_brier_of_hard_labels_is_zero_or_two():
    target = np.eye(3)[[0, 1]]
    pred = np.eye(3)[[0, 2]]
    assert np.allclose(row_brier(pred, target), [0.0, 2.0])


def test_reference_prediction_scores_one():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 9, size=200)
    freq = np.bincount(labels, minlength=9) / 200
    props = rng.dirichlet(np.ones(9), size=5)
    mean = props.mean(axis=0)
    score = competition_score(
        np.tile(freq, (200, 1)), labels, freq, np.tile(mean, (5, 1)), props, mean
    )
    assert np.isclose(score["S"], 1.0)


def test_temperature_one_is_identity():
    probs = np.random.default_rng(1).dirichlet(np.ones(9), size=10)
    assert np.allclose(apply_temperature(probs, 1.0), probs)


def test_fit_temperature_softens_overconfident_predictions():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 9, size=2000)
    wrong = rng.random(2000) < 0.3
    predicted = np.where(wrong, (labels + 1) % 9, labels)
    probs = np.full((2000, 9), 0.001)
    probs[np.arange(2000), predicted] = 0.992
    assert fit_temperature(probs, labels) > 1.0


def test_em_recovers_shifted_priors():
    # Two well-separated Gaussian classes; the classifier is the exact posterior
    # under training priors (0.5, 0.5) and the new sample has priors (0.9, 0.1).
    rng = np.random.default_rng(3)
    labels = (rng.random(20000) < 0.1).astype(int)
    x = rng.normal(loc=np.where(labels == 1, 1.5, -1.5), scale=1.0)
    likelihood = np.stack([np.exp(-0.5 * (x + 1.5) ** 2), np.exp(-0.5 * (x - 1.5) ** 2)], axis=1)
    train_prior = np.array([0.5, 0.5])
    posterior = adjust_to_priors(likelihood, np.ones(2), train_prior)
    _, estimated = em_prior_shift(posterior, train_prior)
    assert np.allclose(estimated, [0.9, 0.1], atol=0.01)
