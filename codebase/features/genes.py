"""Gene selection and per-gene scaling fitted on training cells only."""

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp

from codebase.features.cache import cached_arrays, cells_fingerprint
from codebase.features.normalise import log_cp10k


def select_hvgs(
    adata: ad.AnnData, n_top_genes: int | None, batch_key: str = "sample"
) -> np.ndarray:
    """Indices of highly variable genes, ranked within each sample and then combined.

    Uses scanpy's `seurat` flavour on log-CP10k data with `batch_key`, which
    prefers genes that are variable in many samples over genes driven by one
    sample. `n_top_genes=None` keeps every gene.
    """
    n_genes = adata.n_vars
    if n_top_genes is None or n_top_genes >= n_genes:
        return np.arange(n_genes)

    def compute():
        normalised = ad.AnnData(log_cp10k(adata.X), obs=adata.obs[[batch_key]].copy())
        sc.pp.highly_variable_genes(
            normalised, flavor="seurat", n_top_genes=n_top_genes, batch_key=batch_key
        )
        return {"indices": np.flatnonzero(normalised.var["highly_variable"].to_numpy())}

    config = {"n_top_genes": n_top_genes, "batch_key": batch_key, "flavor": "seurat"}
    return cached_arrays("hvg", config, cells_fingerprint(adata.obs_names), compute)["indices"]


class GeneScaler:
    """Per-gene standardisation with statistics from the fit cells, clipped at +-`clip`."""

    def __init__(self, clip: float = 10.0):
        self.clip = clip

    def fit(self, features: sp.spmatrix | np.ndarray, fit_cells: str) -> "GeneScaler":
        def compute():
            dense = features.toarray() if sp.issparse(features) else features
            return {"mean": dense.mean(axis=0), "std": dense.std(axis=0)}

        stats = cached_arrays("gene_scaler", {"n_genes": features.shape[1]}, fit_cells, compute)
        self.mean_ = stats["mean"].astype(np.float32)
        self.std_ = np.where(stats["std"] > 0, stats["std"], 1.0).astype(np.float32)
        return self

    def transform(self, features: sp.spmatrix | np.ndarray) -> np.ndarray:
        dense = features.toarray() if sp.issparse(features) else np.asarray(features)
        scaled = (dense - self.mean_) / self.std_
        return np.clip(scaled, -self.clip, self.clip, out=scaled)
