"""Batch-corrected low-dimensional embedding of training and target cells (Harmony on PCA).

PCA and Harmony are unsupervised, so they are fit on the training and the
unlabelled target cells together (transductive). HVGs are selected on the
training cells only. Harmony (Korsunsky et al., 2019) removes the per-sample
batch effect from the principal components.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from codebase.features.cache import cached_arrays, cells_fingerprint
from codebase.features.genes import GeneScaler, select_hvgs
from codebase.features.io import SingleCellData
from codebase.features.normalise import log_cp10k


def harmony_embedding(
    train: SingleCellData,
    target: SingleCellData,
    n_hvg: int = 2000,
    n_pcs: int = 50,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Harmony-corrected PCs of (train cells, target cells)."""
    fingerprint = cells_fingerprint(train.adata.obs_names) + cells_fingerprint(
        target.adata.obs_names
    )

    def compute():
        import harmonypy

        genes = select_hvgs(train.adata, n_hvg)
        train_x = log_cp10k(train.adata.X)[:, genes]
        target_x = log_cp10k(target.adata.X)[:, genes]
        scaler = GeneScaler().fit(
            train_x, cells_fingerprint(train.adata.obs_names) + f"_hvg{n_hvg}"
        )
        features = np.vstack([scaler.transform(train_x), scaler.transform(target_x)])
        pcs = PCA(n_components=n_pcs, random_state=seed).fit_transform(features)
        meta = pd.DataFrame({"sample": np.concatenate([train.samples, target.samples])})
        harmony = harmonypy.run_harmony(pcs, meta, ["sample"], random_state=seed, verbose=False)
        corrected = np.asarray(harmony.Z_corr)
        if corrected.shape[0] != pcs.shape[0]:
            corrected = corrected.T
        return {"embedding": corrected.astype(np.float32)}

    config = {"n_hvg": n_hvg, "n_pcs": n_pcs, "seed": seed}
    embedding = cached_arrays("harmony", config, fingerprint, compute)["embedding"]
    n_train = train.adata.n_obs
    return embedding[:n_train], embedding[n_train:]
