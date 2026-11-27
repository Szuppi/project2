"""Pipeline 2: prior-regularised weighted constrained least squares.

For a bulk profile y, signature S (genes x types) and prior proportions p0
(the predicted composition of the matching single-cell sample) we solve

    min_{p, c}  || W (y - c S p) ||^2 + lambda c^2 || p - p0 ||^2
    s.t.        p >= 0,  sum(p) = 1,  c > 0,

where c absorbs the unknown scale of the bulk sample (number of cells times
sequencing depth). Substituting q = c p turns this into a non-negative least
squares problem in q, because c = sum(q) and c (p - p0) = (I - p0 1^T) q:

    min_{q >= 0}  || W (y - S q) ||^2 + lambda || (I - p0 1^T) q ||^2,

and p = q / sum(q) satisfies both constraints exactly. y and S are scaled so
that c is close to one and || W y || = 1, which makes lambda comparable across
samples. lambda = 0 is plain W-CLS; large lambda returns the prior.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from codebase.features.io import CELL_TYPES, BulkData, SingleCellData
from codebase.features.markers import marker_statistics, select_markers
from codebase.features.signature import (
    fit_gene_bias,
    residual_variance,
    sample_signature,
    signature_matrix,
)

WEIGHTINGS = ("none", "poisson", "inverse_variance")


@dataclass
class WCLSConfig:
    lam: float = 0.0
    weighting: str = "poisson"


def gene_weights(
    weighting: str, expected: np.ndarray, residual_var: np.ndarray | None = None
) -> np.ndarray:
    """Row weights of W for relative expression profiles.

    poisson: 1 / sqrt(expected), the standard deviation of a count is the
    square root of its mean. inverse_variance: 1 / sqrt of the gene's residual
    variance across the training bulks, which down-weights genes whose
    single-cell -> bulk relation is unstable.
    """
    if weighting == "none":
        return np.ones_like(expected)
    if weighting == "poisson":
        return 1.0 / np.sqrt(expected + 1e-6)
    if weighting == "inverse_variance":
        return 1.0 / np.sqrt(residual_var + np.median(residual_var) * 1e-3 + 1e-12)
    raise ValueError(f"unknown weighting {weighting!r}")


def deconvolve(
    y: np.ndarray, signature: np.ndarray, prior: np.ndarray, lam: float, weights: np.ndarray
) -> np.ndarray:
    y = y / y.sum()
    signature = signature / (signature @ prior).sum()
    weighted_y = weights * y
    norm = np.linalg.norm(weighted_y)
    design = weights[:, None] * signature / norm
    n_types = len(prior)
    penalty = np.sqrt(lam) * (np.eye(n_types) - np.outer(prior, np.ones(n_types)))
    q, _ = nnls(
        np.vstack([design, penalty]),
        np.concatenate([weighted_y / norm, np.zeros(n_types)]),
        maxiter=50 * n_types,
    )
    if q.sum() <= 0:
        return prior.copy()
    return q / q.sum()


SIGNATURE_SOURCES = ("pooled", "own_sample")


class SignatureDeconvolver:
    """Bias-corrected signature deconvolution of bulk samples, regularised towards p0.

    `signature_source` decides where the signature of a bulk sample comes from:
    "pooled" uses all labelled training cells, "own_sample" uses the cells of the
    bulk's own single-cell sample, weighted by their (predicted) cell-type
    probabilities. The gene bias and residual variances are always fit on the
    labelled training bulks, each with the signature of the same kind built
    from true labels; `bias_trim` replaces the median of the bias by a
    trimmed mean (see fit_gene_bias).
    """

    def __init__(self, signature_source: str, bias_trim: float | None = None):
        if signature_source not in SIGNATURE_SOURCES:
            raise ValueError(f"unknown signature source {signature_source!r}")
        self.signature_source = signature_source
        self.bias_trim = bias_trim

    def fit(self, train_sc: SingleCellData, train_bulk: BulkData) -> "SignatureDeconvolver":
        labels = np.eye(len(CELL_TYPES))[train_sc.labels()]
        self.marker_stats_ = marker_statistics(train_sc)
        self.pooled_signature_ = signature_matrix(train_sc.adata.X, labels)

        bulk_ids = train_bulk.metadata.index.tolist()
        if self.signature_source == "pooled":
            signatures = {bulk_id: self.pooled_signature_ for bulk_id in bulk_ids}
        else:
            per_sample = {
                sample: sample_signature(train_sc, sample, labels)
                for sample in train_bulk.metadata["sample"].unique()
            }
            signatures = {b: per_sample[train_bulk.metadata.loc[b, "sample"]] for b in bulk_ids}
        self.training_signatures_ = signatures
        self.bias_ = fit_gene_bias(train_bulk, bulk_ids, signatures, self.bias_trim)
        self.residual_var_ = residual_variance(train_bulk, bulk_ids, signatures, self.bias_)
        return self

    def prepare(
        self,
        target_sc: SingleCellData,
        cell_probs: np.ndarray,
        target_bulk: BulkData,
        signature_weights: np.ndarray | None = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """(bulk counts, bias-corrected signature, prior) for every target bulk sample.

        The prior is the mean of `cell_probs` in the bulk's sample. The own-sample
        signature weights each cell by `signature_weights`, which default to
        `cell_probs` but may be sharpened or hardened versions of them.
        """
        if signature_weights is None:
            signature_weights = cell_probs
        prepared = {}
        for bulk_id, sample in target_bulk.metadata["sample"].items():
            mask = target_sc.samples == sample
            prior = cell_probs[mask].mean(axis=0)
            if self.signature_source == "pooled":
                signature = self.pooled_signature_
            else:
                signature = sample_signature(target_sc, sample, signature_weights)
            y = target_bulk.counts[bulk_id].to_numpy(dtype=float)
            prepared[bulk_id] = (y, signature * self.bias_[:, None], prior)
        return prepared

    def selected_genes(self, n_markers: int | None, fold_change: float | None) -> np.ndarray:
        return select_markers(self.marker_stats_, n_markers, fold_change)

    def predict(
        self,
        prepared: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        n_markers: int | None,
        fold_change: float | None,
        config: WCLSConfig,
        residual_var: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """W-CLS proportions; `residual_var` replaces the variances from the training bulks."""
        genes = self.selected_genes(n_markers, fold_change)
        if residual_var is None:
            residual_var = self.residual_var_
        rows = {}
        for bulk_id, (y, signature, prior) in prepared.items():
            y_genes, signature_genes = y[genes], signature[genes]
            expected = signature_genes @ prior
            weights = gene_weights(config.weighting, expected / expected.sum(), residual_var[genes])
            rows[bulk_id] = deconvolve(y_genes, signature_genes, prior, config.lam, weights)
        return pd.DataFrame.from_dict(rows, orient="index", columns=CELL_TYPES)

    def condition_number(self, n_markers: int | None, fold_change: float | None) -> float:
        """Condition number of the column-normalised pooled signature on the selected genes."""
        signature = self.pooled_signature_[self.selected_genes(n_markers, fold_change)]
        return float(np.linalg.cond(signature / signature.sum(axis=0)))
