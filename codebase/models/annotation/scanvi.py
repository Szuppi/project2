"""Pipeline B: semi-supervised integration with scVI followed by scANVI label transfer.

Training cells keep their labels, target cells enter as "Unknown". scVI learns
a latent space that models raw counts with a negative binomial likelihood and
removes the per-sample batch effect (batch = sample); scANVI then adds a
classifier on that latent space and is trained on labelled and unlabelled
cells together, so the target cells shape the latent space they are
classified in. The model is therefore transductive: it is fit for one set of
target cells at a time.

With `unlabelled_pool="target_and_test"` the Kaggle test cells join the
unlabelled pool as well (only their expression, they have no labels). In
cross-validation this gives the latent space the same test samples that the
final fit sees; in the final fit, where the target already is the test set,
nothing is added.

The KL term of both models is warmed up linearly over `scvi_kl_warmup` and
`scanvi_kl_warmup` epochs (None: full weight from the first epoch). The
default of 400 is the scvi-tools default; with 200 scVI epochs the warm-up
stops halfway (KL weight 0.5), and scANVI fine-tuning restarts it from 0.

`n_samples_per_label` caps the labelled cells per type in every scANVI
epoch (class-balanced sampling); None uses every labelled cell.

`use_batch_norm`, `use_layer_norm`, `encode_covariates` and `dropout_rate`
set the scVI architecture, which scANVI inherits. The defaults are those of
scvi-tools; scArches uses layer norm only, covariates in the encoder and
dropout 0.2, so that a cell's encoding does not depend on the other cells of
its mini-batch.

With `mapping="query"` the model follows the scArches query mapping instead:
scVI and scANVI are trained on the training cells alone, and the reference
scANVI is then extended to the target cells with `SCANVI.load_query_data`
and fine-tuned on them for `query_epochs` epochs without weight decay. The
target cells then cannot shape the reference latent space, so the result no
longer depends on the composition of the unlabelled pool.
"""

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd

from codebase.features.genes import select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData, load_single_cell

UNLABELLED = "Unknown"
UNLABELLED_POOLS = ("target", "target_and_test")
MAPPINGS = ("joint", "query")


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
    unlabelled_pool: str = "target"
    scvi_kl_warmup: int | None = 400
    scanvi_kl_warmup: int | None = 400
    use_batch_norm: str = "both"
    use_layer_norm: str = "none"
    encode_covariates: bool = False
    dropout_rate: float = 0.1
    mapping: str = "joint"
    query_epochs: int = 100
    # labelled cells drawn per cell type in every scANVI epoch (None: all labelled cells)
    n_samples_per_label: int | None = None
    # weight of the classification loss in scANVI, and a linear instead of an MLP classifier
    classification_ratio: int = 50
    linear_classifier: bool = False


def joint_anndata(
    train: SingleCellData, unlabelled: SingleCellData, genes: np.ndarray, label_names: list[str]
) -> ad.AnnData:
    """Counts of `genes` of the training cells, then the unlabelled cells ("Unknown")."""
    labels = np.concatenate(
        [
            train.adata.obs["cell_type"].astype(str).to_numpy(),
            [UNLABELLED] * unlabelled.adata.n_obs,
        ]
    )
    obs = pd.DataFrame(
        {
            "sample": np.concatenate([train.samples, unlabelled.samples]),
            "label": pd.Categorical(labels, categories=list(label_names) + [UNLABELLED]),
        },
        index=np.concatenate([train.adata.obs_names, unlabelled.adata.obs_names]),
    )
    counts = ad.concat([train.adata[:, genes], unlabelled.adata[:, genes]]).X
    return ad.AnnData(counts, obs=obs)


class ScanviAnnotator:
    transductive = True

    def __init__(self, config: ScanviConfig):
        if config.unlabelled_pool not in UNLABELLED_POOLS:
            raise ValueError(f"unknown unlabelled pool {config.unlabelled_pool!r}")
        if config.mapping not in MAPPINGS:
            raise ValueError(f"unknown mapping {config.mapping!r}")
        self.config = config

    def _unlabelled_cells(self, train: SingleCellData, target: SingleCellData) -> SingleCellData:
        if self.config.unlabelled_pool == "target":
            return target
        test = load_single_cell("test")
        known = set(train.samples) | set(target.samples)
        extra = test.subset(~np.isin(test.samples, list(known)))
        if extra.adata.n_obs == 0:
            return target
        merged = ad.concat([target.adata, extra.adata], join="inner")
        return SingleCellData(merged)

    def _loader_kwargs(self, n_cells: int) -> dict:
        # BatchNorm cannot train on a last mini-batch of a single cell; the batches are
        # shuffled every epoch, so dropping it leaves out a different cell each time
        if n_cells % self.config.batch_size == 1:
            return {"datasplitter_kwargs": {"drop_last": True}}
        return {}

    def _train_kwargs(self, n_cells: int, kl_warmup: int | None) -> dict:
        return {
            "train_size": 1.0,
            "batch_size": self.config.batch_size,
            "accelerator": "gpu",
            "devices": 1,
            "enable_progress_bar": False,
            "plan_kwargs": {"n_epochs_kl_warmup": kl_warmup},
            **self._loader_kwargs(n_cells),
        }

    def _scvi_model(self, adata):
        import scvi

        scvi.model.SCVI.setup_anndata(adata, batch_key="sample", labels_key="label")
        return scvi.model.SCVI(
            adata,
            n_latent=self.config.n_latent,
            n_layers=self.config.n_layers,
            gene_likelihood=self.config.gene_likelihood,
            use_batch_norm=self.config.use_batch_norm,
            use_layer_norm=self.config.use_layer_norm,
            encode_covariates=self.config.encode_covariates,
            dropout_rate=self.config.dropout_rate,
        )

    def _scanvi_model(self, vae):
        import scvi

        return scvi.model.SCANVI.from_scvi_model(
            vae,
            unlabeled_category=UNLABELLED,
            linear_classifier=self.config.linear_classifier,
        )

    def _scanvi_train_kwargs(self, n_cells: int) -> dict:
        kwargs = self._train_kwargs(n_cells, self.config.scanvi_kl_warmup)
        kwargs["plan_kwargs"]["classification_ratio"] = self.config.classification_ratio
        return kwargs

    def _fit_query_mapping(self, adata, n_train: int):
        """scVI and scANVI on the training cells, then the scANVI model mapped to the rest."""
        import scvi

        reference, query = adata[:n_train].copy(), adata[n_train:].copy()
        vae = self._scvi_model(reference)
        vae.train(
            max_epochs=self.config.scvi_epochs,
            **self._train_kwargs(n_train, self.config.scvi_kl_warmup),
        )
        scanvi = self._scanvi_model(vae)
        scanvi.train(max_epochs=self.config.scanvi_epochs, **self._scanvi_train_kwargs(n_train))
        mapped = scvi.model.SCANVI.load_query_data(query, scanvi)
        query_kwargs = self._scanvi_train_kwargs(query.n_obs)
        query_kwargs["plan_kwargs"]["weight_decay"] = 0.0
        mapped.train(max_epochs=self.config.query_epochs, **query_kwargs)
        return mapped

    def fit_models(self, train: SingleCellData, target: SingleCellData):
        """Fitted scVI and scANVI models and their AnnData (training cells, then target cells).

        With the query mapping no scVI model covers the target cells, and None is
        returned in its place.
        """
        import scvi

        scvi.settings.seed = self.config.seed
        scvi.settings.dl_num_workers = 0

        genes = select_hvgs(train.adata, self.config.n_hvg)
        if self.config.mapping == "query":
            unlabelled = target
        else:
            unlabelled = self._unlabelled_cells(train, target)
        adata = joint_anndata(train, unlabelled, genes, CELL_TYPES)
        if self.config.mapping == "query":
            return None, self._fit_query_mapping(adata, train.adata.n_obs), adata
        return (*self._fit_joint(adata), adata)

    def _fit_joint(self, adata):
        """scVI and then scANVI on the labelled and unlabelled cells of `adata` together."""

        vae = self._scvi_model(adata)
        vae.train(
            max_epochs=self.config.scvi_epochs,
            **self._train_kwargs(adata.n_obs, self.config.scvi_kl_warmup),
        )
        scanvi = self._scanvi_model(vae)
        scanvi_kwargs = self._scanvi_train_kwargs(adata.n_obs)
        if self.config.n_samples_per_label is not None:
            scanvi_kwargs["n_samples_per_label"] = self.config.n_samples_per_label
        scanvi.train(max_epochs=self.config.scanvi_epochs, **scanvi_kwargs)
        return vae, scanvi

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        _, scanvi, adata = self.fit_models(train, target)
        # the target cells come first in the unlabelled block
        target_index = np.arange(train.adata.n_obs, train.adata.n_obs + target.adata.n_obs)
        probs = scanvi.predict(adata, indices=target_index, soft=True)
        return probs[CELL_TYPES].to_numpy()
