import anndata as ad
import numpy as np
import scipy.sparse as sp

from codebase.experiments import cross_validation
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.patient_bagging import bagged, subset_predictions
from codebase.features.io import CELL_TYPES, SingleCellData


class PriorModel:
    """Predicts the class frequencies of its training cells, so each fit shows its training set."""

    def fit_predict(self, train, target):
        prior = np.bincount(train.labels(), minlength=len(CELL_TYPES)) / train.adata.n_obs
        return np.tile(prior, (target.adata.n_obs, 1))


def toy_cells() -> SingleCellData:
    patients = ["A", "A", "B", "B", "C", "C"]
    labels = ["T_cells", "T_cells", "B_cells", "B_cells", "NK_cells", "T_cells"]
    adata = ad.AnnData(sp.csr_matrix(np.ones((6, 2), dtype=np.float32)))
    adata.obs_names = [f"c{i}" for i in range(6)]
    adata.obs["patient"] = patients
    adata.obs["sample"] = patients
    adata.obs["cell_type"] = labels
    return SingleCellData(adata)


def test_subset_fits_leave_out_the_dropped_patient(monkeypatch, tmp_path):
    monkeypatch.setattr(cross_validation, "PREDICTION_CACHE_DIR", tmp_path)
    sc = toy_cells()
    folds = leave_one_patient_out(sc)
    subsets = subset_predictions("prior", PriorModel, {"x": 1}, sc, 0, log=lambda _: None)
    t, b, nk = (CELL_TYPES.index(n) for n in ["T_cells", "B_cells", "NK_cells"])

    # held-out A, without B: trained on C only (one NK, one T)
    assert np.isnan(subsets["B"][2:4]).all()
    assert np.allclose(subsets["B"][0, [t, nk]], [0.5, 0.5])
    # held-out A, without C: trained on B only
    assert np.isclose(subsets["C"][0, b], 1.0)

    standard = np.zeros((6, len(CELL_TYPES)))
    result = bagged(standard, subsets, sc, folds, weight_full=0.5)
    expected = 0.5 * 0.5 * (subsets["B"][0] + subsets["C"][0])
    assert np.allclose(result[0], expected)
    assert not np.isnan(result).any()
