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
import pandas as pd

from codebase.features.io import CELL_TYPES, BulkData, SingleCellData

_MIN_CONCENTRATION = 1e-3  # keeps the Dirichlet defined for rare but present types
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

    def simulate(self, sc: SingleCellData, sample: str, sample_index: int) -> BulkData:
        """`n_per_sample` pseudobulks of one labelled sample; the seed depends on `sample_index`."""
        rng = np.random.default_rng([self.config.seed, sample_index])
        mask = sc.samples == sample
        counts = sc.adata.X[mask].T.tocsr()  # genes x cells
        labels = sc.labels()[mask]
        cells_of_type = [np.flatnonzero(labels == t) for t in range(len(CELL_TYPES))]
        composition = np.array([len(c) for c in cells_of_type]) / mask.sum()
        present = composition > 0

        n_cells = mask.sum()
        profiles, proportions = [], []
        for _ in range(self.config.n_per_sample):
            concentration = self.alpha_ * np.maximum(composition[present], _MIN_CONCENTRATION)
            p = np.zeros(len(CELL_TYPES))
            p[present] = rng.dirichlet(concentration)
            n = rng.integers(self.cell_counts_.min(), self.cell_counts_.max() + 1)
            type_counts = rng.multinomial(n, p)
            drawn = np.zeros(n_cells)
            for t, k in enumerate(type_counts):
                if k > 0:
                    np.add.at(drawn, rng.choice(cells_of_type[t], size=k), 1.0)
            expected = (counts @ drawn) * self.bias_
            depth = rng.uniform(self.depths_.min(), self.depths_.max())
            mean = expected / expected.sum() * depth
            profiles.append(self._sample_reads(rng, mean))
            proportions.append(type_counts / n)

        ids = [f"{sample}_sim{i}" for i in range(self.config.n_per_sample)]
        counts_frame = pd.DataFrame(
            np.column_stack(profiles), index=sc.adata.var_names, columns=ids
        )
        metadata = pd.DataFrame({"sample": sample}, index=ids)
        props = pd.DataFrame(proportions, index=ids, columns=CELL_TYPES)
        return BulkData(counts_frame, metadata, props)

    def _sample_reads(self, rng: np.random.Generator, mean: np.ndarray) -> np.ndarray:
        phi = self.dispersion_
        rate = mean.copy()
        noisy = phi > 0
        rate[noisy] = rng.gamma(1.0 / phi[noisy], mean[noisy] * phi[noisy])
        return rng.poisson(rate).astype(float)
