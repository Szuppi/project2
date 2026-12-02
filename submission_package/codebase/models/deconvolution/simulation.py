"""Pseudobulk simulation around each labelled single-cell sample.

The real bulk samples are mixtures of whole cells of their own single-cell
sample, with proportions that deviate from the sample's composition far more
than cell subsampling would explain. A simulated bulk of sample s follows the
same recipe:

1. proportions p ~ Dirichlet(alpha * p0), p0 = composition of s; alpha is the
   method-of-moments estimate from labelled replicates, using
   E ||p - p0||^2 = (1 - sum(p0^2)) / (alpha + 1);
2. n cells, n uniform over the cell counts of the labelled bulks; type counts
   ~ Multinomial(n, p), and the true proportions are these counts / n;
3. the counts of that many cells of each type, drawn with replacement from
   s, are summed and multiplied by the single-cell -> bulk gene bias;
4. reads at a depth drawn from the labelled bulks, with negative binomial
   noise whose per-gene dispersion is estimated from the residuals of the
   labelled bulks around their bias-corrected expected profile.
"""

from dataclasses import dataclass

import numpy as np

from codebase.features.io import CELL_TYPES, BulkData, SingleCellData

_MAX_DISPERSION = 10.0


def cell_count(proportions: np.ndarray, max_cells: int = 5000) -> int:
    """Smallest n for which n * proportions are integers (bulks are mixtures of whole cells)."""
    for n in range(1, max_cells + 1):
        scaled = n * proportions
        if np.abs(scaled - np.round(scaled)).max() < 1e-6:
            return n
    raise ValueError("proportions are not fractions of a whole number of cells")


def dirichlet_concentration(replicates: np.ndarray, compositions: np.ndarray) -> float:
    """Method-of-moments alpha from bulk proportions and the compositions they deviate from."""
    spread = ((replicates - compositions) ** 2).sum(axis=1).mean()
    diversity = (1 - (compositions**2).sum(axis=1)).mean()
    return float(diversity / spread - 1)


def negative_binomial_dispersion(
    bulk: BulkData, bulk_ids: list[str], signatures: dict[str, np.ndarray], bias: np.ndarray
) -> np.ndarray:
    """Per-gene dispersion phi of Var(y) = mu + phi mu^2, from the residuals of labelled bulks."""
    excess, mean_sq = [], []
    for bulk_id in bulk_ids:
        observed = bulk.counts[bulk_id].to_numpy(dtype=float)
        expected = (signatures[bulk_id] * bias[:, None]) @ bulk.proportions.loc[bulk_id].to_numpy()
        expected = expected / expected.sum() * observed.sum()
        excess.append((observed - expected) ** 2 - expected)
        mean_sq.append(expected**2)
    phi = np.mean(excess, axis=0) / np.clip(np.mean(mean_sq, axis=0), 1e-12, None)
    return np.clip(phi, 0.0, _MAX_DISPERSION)


@dataclass
class SimulationConfig:
    n_per_sample: int = 500
    seed: int = 0


class PseudobulkSimulator:
    def __init__(self, config: SimulationConfig):
        self.config = config

    def fit(
        self,
        sc: SingleCellData,
        bulk: BulkData,
        signatures: dict[str, np.ndarray],
        bias: np.ndarray,
    ) -> "PseudobulkSimulator":
        """Estimate alpha, cell counts, depths and dispersions from the labelled bulks."""
        bulk_ids = bulk.metadata.index.tolist()
        labels = sc.labels()
        compositions = np.vstack(
            [
                np.bincount(labels[sc.samples == sample], minlength=len(CELL_TYPES))
                / (sc.samples == sample).sum()
                for sample in bulk.metadata["sample"]
            ]
        )
        replicates = bulk.proportions.loc[bulk_ids].to_numpy()
        self.alpha_ = dirichlet_concentration(replicates, compositions)
        self.cell_counts_ = np.array([cell_count(p) for p in replicates])
        self.depths_ = bulk.counts[bulk_ids].sum(axis=0).to_numpy(dtype=float)
        self.dispersion_ = negative_binomial_dispersion(bulk, bulk_ids, signatures, bias)
        self.bias_ = bias
        return self
