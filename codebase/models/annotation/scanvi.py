"""Pipeline B: semi-supervised integration with scVI followed by scANVI label transfer.

Training cells keep their labels, target cells enter as "Unknown". scVI learns
a latent space that models raw counts with a negative binomial likelihood and
removes the per-sample batch effect (batch = sample); scANVI then adds a
classifier on that latent space and is trained on labelled and unlabelled
cells together, so the target cells shape the latent space they are
classified in. The model is therefore transductive: it is fit for one set of
target cells at a time.
"""

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd

from codebase.features.genes import select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData

UNLABELLED = "Unknown"


@dataclass
class ScanviConfig:
    n_hvg: int | None = 2000
    n_latent: int = 30
    n_layers: int = 2
    gene_likelihood: str = "nb"
    scvi_epochs: int = 200
    scanvi_epochs: int = 30
    batch_size: int = 512
    seed: int = 0


class ScanviAnnotator:
    transductive = True

    def __init__(self, config: ScanviConfig):
        self.config = config

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        import scvi

        scvi.settings.seed = self.config.seed
        scvi.settings.dl_num_workers = 0

        genes = select_hvgs(train.adata, self.config.n_hvg)
        labels = np.concatenate(
            [train.adata.obs["cell_type"].astype(str).to_numpy(), [UNLABELLED] * target.adata.n_obs]
        )
        obs = pd.DataFrame(
            {
                "sample": np.concatenate([train.samples, target.samples]),
                "label": pd.Categorical(labels, categories=CELL_TYPES + [UNLABELLED]),
            },
            index=np.concatenate([train.adata.obs_names, target.adata.obs_names]),
        )
        counts = ad.concat([train.adata[:, genes], target.adata[:, genes]]).X
        adata = ad.AnnData(counts, obs=obs)

        scvi.model.SCVI.setup_anndata(adata, batch_key="sample", labels_key="label")
        vae = scvi.model.SCVI(
            adata,
            n_latent=self.config.n_latent,
            n_layers=self.config.n_layers,
            gene_likelihood=self.config.gene_likelihood,
        )
        vae.train(
            max_epochs=self.config.scvi_epochs,
            train_size=1.0,
            batch_size=self.config.batch_size,
            accelerator="gpu",
            devices=1,
            enable_progress_bar=False,
        )
        scanvi = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category=UNLABELLED)
        scanvi.train(
            max_epochs=self.config.scanvi_epochs,
            train_size=1.0,
            batch_size=self.config.batch_size,
            accelerator="gpu",
            devices=1,
            enable_progress_bar=False,
        )
        target_index = np.arange(train.adata.n_obs, adata.n_obs)
        probs = scanvi.predict(adata, indices=target_index, soft=True)
        return probs[CELL_TYPES].to_numpy()
