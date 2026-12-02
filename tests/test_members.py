import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

from codebase.experiments.member_screen import log_odds_correlations, nk_share
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.models.annotation.detection_logreg import detected
from codebase.models.annotation.mlp import MLPAnnotator, MLPConfig

T, NK, MYO = (CELL_TYPES.index(name) for name in ("T_cells", "NK_cells", "Myofibroblasts"))


def test_detection_features_are_binary():
    adata = ad.AnnData(sp.csr_matrix(np.array([[0, 3, 1], [2, 0, 0]], dtype=np.float32)))
    assert np.array_equal(detected(SingleCellData(adata), np.array([0, 1])), [[0, 1], [1, 0]])


def test_mlp_training_is_reproducible():
    rng = np.random.default_rng(0)
    features = torch.from_numpy(rng.normal(size=(64, 5)).astype(np.float32))
    labels = torch.from_numpy(rng.integers(0, len(CELL_TYPES), size=64))
    model = MLPAnnotator(MLPConfig(hidden=(8,), n_epochs=3, batch_size=16))
    first, second = (model._train_network(features, labels, seed=3) for _ in range(2))
    with torch.no_grad():
        assert torch.equal(first(features), second(features))


def test_nk_share_and_log_odds_correlation():
    cells = np.zeros((3, len(CELL_TYPES)))
    cells[0, [T, NK]] = [0.75, 0.25]
    cells[1, [T, NK]] = [0.3, 0.3]
    cells[2, MYO] = 1.0
    assert np.isclose(nk_share(cells), (0.25 + 0.5) / 2)

    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(len(CELL_TYPES)), size=50)
    labels = rng.choice([T, NK, MYO], size=50)
    correlations = log_odds_correlations(probs, probs, labels)
    assert np.allclose(list(correlations.values()), 1.0)
