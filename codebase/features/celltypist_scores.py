"""Decision scores of a pretrained CellTypist model as per-cell features.

CellTypist (Domínguez Conde et al., Science 376:eabl5197, 2022; MIT licence)
is a logistic regression over log1p CP10k expression, trained on immune
cells from 20 tissues of 18 studies. Immune_All_Low has 98 fine immune
types, Immune_All_High 32 coarse ones (both v2, 2022-07-16). The model is
fixed, so scoring training and test cells with it does not use our labels
and needs no cross-validation. Its training studies could not all be checked
against our data, so it carries a contamination risk.

Only `celltypist.annotate` in "best match" mode is used, without majority
voting or over-clustering, so the scores are deterministic. Genes of the
model that are missing from our 7,725-gene panel are dropped by CellTypist,
which shifts the decision scores but keeps them comparable between cells.

The model files are expected in `LOGS_DIR/celltypist_models/` (download with
`celltypist.models.download_models`, folder set by the CELLTYPIST_FOLDER
environment variable to that directory); their SHA-256 is part of the cache
key.
"""

import hashlib

import anndata as ad
import numpy as np
import pandas as pd

from codebase.features.cache import cached_arrays, cells_fingerprint
from codebase.features.io import SingleCellData
from codebase.features.normalise import log_cp10k
from codebase.paths import LOGS_DIR

MODEL_DIR = LOGS_DIR / "celltypist_models" / "data" / "models"


def _model_path(model_name: str):
    return MODEL_DIR / f"{model_name}.pkl"


def celltypist_scores(data: SingleCellData, model_name: str = "Immune_All_Low") -> pd.DataFrame:
    """Decision scores (cells x the model's cell types)."""
    import celltypist

    path = _model_path(model_name)
    model = celltypist.models.Model.load(str(path))

    def compute():
        query = ad.AnnData(log_cp10k(data.adata.X), obs=pd.DataFrame(index=data.adata.obs_names))
        query.var_names = data.adata.var_names
        result = celltypist.annotate(query, model=model, majority_voting=False)
        return {
            "decision": result.decision_matrix.to_numpy(dtype=np.float32),
            "cells": data.adata.obs_names.to_numpy(dtype=str),
        }

    config = {
        "model": model_name,
        "version": model.description.get("version"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "celltypist": celltypist.__version__,
    }
    stored = cached_arrays("celltypist", config, cells_fingerprint(data.adata.obs_names), compute)
    scores = pd.DataFrame(stored["decision"], index=stored["cells"], columns=model.cell_types)
    return scores.loc[data.adata.obs_names]
