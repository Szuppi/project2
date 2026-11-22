"""Marker genes per cell type, ranked by differential expression on training cells.

Two selections are supported, both with k genes per cell type:

- overlapping: the k genes with the highest one-vs-rest Wilcoxon score of each
  type; a gene may be a marker of several types (e.g. NKG7 for NK and T cells).
- exclusive: every gene is assigned to the type with the highest mean
  expression and kept only if that mean is at least `fold_change` times the
  second-highest type mean; each type then takes its k best-scoring genes.
  Sorted by type, the signature matrix becomes close to block-diagonal.
"""

import anndata as ad
import numpy as np
import scanpy as sc

from codebase.features.cache import cached_arrays, cells_fingerprint
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.normalise import log_cp10k

_PSEUDOCOUNT = 0.01  # in CP10k units, keeps the fold change finite for unexpressed genes


def marker_statistics(
    data: SingleCellData, cell_types: tuple[str, ...] = tuple(CELL_TYPES)
) -> dict[str, np.ndarray]:
    """Wilcoxon scores and mean CP10k expression (both `cell_types` x genes).

    Every type is tested against the other types in `cell_types`; `data` should
    contain only cells of those types.
    """

    def compute():
        normalised = log_cp10k(data.adata.X)
        obs = data.adata.obs[["cell_type"]].astype(str).copy()
        adata = ad.AnnData(normalised, obs=obs)
        adata.var_names = data.adata.var_names
        sc.tl.rank_genes_groups(
            adata, "cell_type", groups=list(cell_types), method="wilcoxon", n_genes=adata.n_vars
        )
        gene_position = {gene: i for i, gene in enumerate(adata.var_names)}
        scores = np.zeros((len(cell_types), adata.n_vars))
        for t, cell_type in enumerate(cell_types):
            names = adata.uns["rank_genes_groups"]["names"][cell_type]
            values = adata.uns["rank_genes_groups"]["scores"][cell_type]
            scores[t, [gene_position[name] for name in names]] = values

        cp10k = normalised.copy()
        cp10k.data = np.expm1(cp10k.data)
        labels = data.labels()
        means = np.vstack(
            [
                np.asarray(cp10k[labels == CELL_TYPES.index(name)].mean(axis=0)).ravel()
                for name in cell_types
            ]
        )
        return {"scores": scores, "means": means}

    config = {} if tuple(cell_types) == tuple(CELL_TYPES) else {"cell_types": list(cell_types)}
    fingerprint = cells_fingerprint(data.adata.obs_names)
    return cached_arrays("marker_statistics", config, fingerprint, compute)


def select_markers(
    stats: dict[str, np.ndarray], k: int | None, fold_change: float | None = None
) -> np.ndarray:
    """Indices of the selected marker genes. `k=None` returns all genes."""
    scores, means = stats["scores"], stats["means"]
    n_genes = scores.shape[1]
    if k is None:
        return np.arange(n_genes)

    if fold_change is None:
        chosen = [np.argsort(-scores[t])[:k] for t in range(len(CELL_TYPES))]
        return np.unique(np.concatenate(chosen))

    ordered = np.sort(means, axis=0)
    ratio = (ordered[-1] + _PSEUDOCOUNT) / (ordered[-2] + _PSEUDOCOUNT)
    owner = means.argmax(axis=0)
    chosen = []
    for t in range(len(CELL_TYPES)):
        candidates = np.flatnonzero((owner == t) & (ratio >= fold_change))
        best = candidates[np.argsort(-scores[t, candidates])][:k]
        chosen.append(best)
    return np.unique(np.concatenate(chosen))
