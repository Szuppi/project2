"""Adjusting classifier outputs to new class priors (Saerens, Latinne & Decaestecker, 2002).

The classifier's posteriors p_t(w|x) were learned under the training priors
p_t(w). For a new sample whose priors p(w) are unknown, EM alternates between
re-weighting the posteriors with the current prior ratio (eq. 4 of the paper)
and re-estimating the priors as the mean adjusted posterior.
"""

import numpy as np


def adjust_to_priors(
    probs: np.ndarray, train_prior: np.ndarray, new_prior: np.ndarray
) -> np.ndarray:
    weighted = probs * (new_prior / train_prior)
    return weighted / weighted.sum(axis=1, keepdims=True)


def em_prior_shift(
    probs: np.ndarray,
    train_prior: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the adjusted posteriors and the estimated priors of one sample."""
    train_prior = np.clip(train_prior, 1e-12, None)
    prior = train_prior.copy()
    adjusted = probs
    for _ in range(max_iter):
        adjusted = adjust_to_priors(probs, train_prior, prior)
        new_prior = adjusted.mean(axis=0)
        converged = np.max(np.abs(new_prior - prior)) < tol
        prior = new_prior
        if converged:
            break
    return adjusted, prior


def em_prior_shift_per_sample(
    probs: np.ndarray, samples: np.ndarray, train_prior: np.ndarray
) -> np.ndarray:
    """Run the EM correction independently within every sample."""
    adjusted = np.empty_like(probs)
    for sample in np.unique(samples):
        mask = samples == sample
        adjusted[mask], _ = em_prior_shift(probs[mask], train_prior)
    return adjusted
