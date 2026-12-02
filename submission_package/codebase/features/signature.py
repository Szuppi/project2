"""Signature matrices and the systematic single-cell -> bulk gene bias.

Bulk proportions are fractions of cells, so the signature holds the mean raw
count per cell of every gene and cell type (genes x CELL_TYPES); a mixture of
n cells with proportions p then has expected counts n * S @ p.

The bulk profiles differ from the matching single-cell pseudobulk by a gene
specific factor that is very similar across samples. It is estimated as the
median log ratio between training bulks and the pseudobulk predicted from
their true proportions.
"""

import numpy as np
import scipy.sparse as sp
from scipy import stats

from codebase.features.io import BulkData, SingleCellData


def signature_matrix(counts: sp.spmatrix, cell_weights: np.ndarray) -> np.ndarray:
    """Mean counts per cell for each type; `cell_weights` (cells x types) may be soft labels."""
    totals = np.asarray(cell_weights.sum(axis=0)).ravel()
    weighted = np.asarray(counts.T @ cell_weights)
    return weighted / np.clip(totals, 1e-9, None)


def sample_signature(sc: SingleCellData, sample: str, cell_weights: np.ndarray) -> np.ndarray:
    mask = sc.samples == sample
    return signature_matrix(sc.adata.X[mask], cell_weights[mask])


def fit_gene_bias(
    bulk: BulkData,
    bulk_ids: list[str],
    signatures: dict[str, np.ndarray],
    trim: float | None = None,
) -> np.ndarray:
    """Per-gene multiplicative bulk / single-cell factor from labelled bulk samples.

    `signatures` maps each bulk id to the signature used to predict it (the
    pooled training signature, or the signature of the bulk's own sample).
    One pseudo-count is added to both sides of the ratio so that lowly
    expressed genes are shrunk towards a factor of one. The log ratios are
    combined by their median, or by the mean after cutting the share `trim`
    from each end.
    """
    log_ratios = []
    for bulk_id in bulk_ids:
        observed = bulk.counts[bulk_id].to_numpy(dtype=float)
        expected = signatures[bulk_id] @ bulk.proportions.loc[bulk_id].to_numpy()
        expected = expected / expected.sum() * observed.sum()
        log_ratios.append(np.log((observed + 1.0) / (expected + 1.0)))
    if trim is None:
        return np.exp(np.median(log_ratios, axis=0))
    return np.exp(stats.trim_mean(log_ratios, trim, axis=0))


def residual_variance(
    bulk: BulkData, bulk_ids: list[str], signatures: dict[str, np.ndarray], bias: np.ndarray
) -> np.ndarray:
    """Per-gene variance of the relative residual of the bias-corrected signature model."""
    residuals = []
    for bulk_id in bulk_ids:
        observed = bulk.counts[bulk_id].to_numpy(dtype=float)
        expected = (signatures[bulk_id] * bias[:, None]) @ bulk.proportions.loc[bulk_id].to_numpy()
        residuals.append(observed / observed.sum() - expected / expected.sum())
    return np.var(residuals, axis=0)
