import numpy as np
import scipy.sparse as sp


def log_cp10k(counts: sp.spmatrix) -> sp.csr_matrix:
    """Library-size normalise each cell to 10,000 counts and apply log1p."""
    counts = sp.csr_matrix(counts, dtype=np.float32)
    library_size = np.asarray(counts.sum(axis=1)).ravel()
    normalised = sp.diags(1e4 / library_size).astype(np.float32) @ counts
    normalised.data = np.log1p(normalised.data)
    return normalised.tocsr()


def counts_per_million(counts: np.ndarray) -> np.ndarray:
    """Column-wise CPM for a genes x samples bulk matrix."""
    return counts / counts.sum(axis=0, keepdims=True) * 1e6
