"""Loading of the competition files into a small set of containers."""

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from codebase.paths import DATA_DIR

# Column order of sample_submission.csv and train_bulk_props.csv.
CELL_TYPES = [
    "T_cells",
    "B_cells",
    "Endothelial_cells",
    "Fibroblasts",
    "Plasmablasts",
    "Myofibroblasts",
    "NK_cells",
    "Myeloid_cells",
    "Mast_cells",
]


@dataclass
class SingleCellData:
    adata: ad.AnnData  # raw counts in X

    @property
    def samples(self) -> np.ndarray:
        return self.adata.obs["sample"].astype(str).to_numpy()

    @property
    def patients(self) -> np.ndarray:
        return self.adata.obs["patient"].astype(str).to_numpy()

    def labels(self) -> np.ndarray:
        """Integer cell-type labels indexing CELL_TYPES."""
        cell_type = self.adata.obs["cell_type"].astype(str)
        return cell_type.map({name: i for i, name in enumerate(CELL_TYPES)}).to_numpy()

    def subset(self, mask: np.ndarray) -> "SingleCellData":
        return SingleCellData(self.adata[mask].copy())


@dataclass
class BulkData:
    counts: pd.DataFrame  # genes x bulk samples, raw counts
    metadata: pd.DataFrame  # indexed by bulk id
    proportions: pd.DataFrame | None  # bulk samples x CELL_TYPES, training only

    def subset(self, bulk_ids: list[str]) -> "BulkData":
        props = None if self.proportions is None else self.proportions.loc[bulk_ids]
        return BulkData(self.counts[bulk_ids], self.metadata.loc[bulk_ids], props)


def load_single_cell(split: str, data_dir: Path = DATA_DIR) -> SingleCellData:
    adata = ad.read_h5ad(data_dir / f"{split}_sc.h5ad")
    return SingleCellData(adata)


def load_bulk(split: str, data_dir: Path = DATA_DIR) -> BulkData:
    counts = pd.read_csv(data_dir / f"{split}_bulk.csv", index_col="gene")
    metadata = pd.read_csv(data_dir / "bulk_metadata.csv", index_col="id")
    metadata = metadata.loc[counts.columns]
    proportions = None
    if split == "train":
        proportions = pd.read_csv(data_dir / "train_bulk_props.csv", index_col="id")
        proportions = proportions.loc[counts.columns, CELL_TYPES]
    return BulkData(counts, metadata, proportions)


@cache
def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def data_checksums(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Checksums of all competition files, used to key the caches."""
    return {path.name: file_checksum(path) for path in sorted(data_dir.glob("*")) if path.is_file()}
