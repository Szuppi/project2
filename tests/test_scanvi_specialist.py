from dataclasses import asdict

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from codebase.features.cache import cache_key, key_config
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.models.annotation.scanvi import ScanviConfig, joint_anndata
from codebase.models.annotation.scanvi_specialist import (
    ScanviGroupSpecialist,
    ScanviSpecialistConfig,
    gated_cells,
    scanvi_specialist_cache_config,
)
from codebase.models.annotation.specialist import LYMPHOID_CONFUSION, refine_with_specialist


def cells(labels: list[str], prefix: str, sample: str) -> SingleCellData:
    rng = np.random.default_rng(len(labels))
    adata = ad.AnnData(sp.csr_matrix(rng.poisson(2, (len(labels), 6)).astype(np.float32)))
    adata.var_names = [f"g{i}" for i in range(6)]
    adata.obs_names = [f"{prefix}{i}" for i in range(len(labels))]
    adata.obs["cell_type"] = labels
    adata.obs["sample"] = sample
    adata.obs["patient"] = sample
    return SingleCellData(adata)


class FakeScanvi:
    def predict(self, adata, indices, soft):
        rows = len(indices)
        columns = adata.obs["label"].cat.categories[:-1]
        return pd.DataFrame(np.full((rows, len(columns)), 1 / len(columns)), columns=columns)


def test_gate_selects_cells_by_group_mass():
    base = np.zeros((3, len(CELL_TYPES)))
    base[0, CELL_TYPES.index("T_cells")] = 0.3
    base[0, CELL_TYPES.index("NK_cells")] = 0.3  # group mass 0.6
    base[1, CELL_TYPES.index("Myofibroblasts")] = 0.4  # 0.4
    base[2, CELL_TYPES.index("T_cells")] = 0.9
    gated = gated_cells(base, ["a", "b", "c"], LYMPHOID_CONFUSION, 0.5)
    assert gated.tolist() == ["a", "c"]


def test_specialist_fits_on_group_and_gate_and_leaves_other_cells_alone(monkeypatch):
    train = cells(["T_cells", "B_cells", "NK_cells", "Myofibroblasts", "T_cells"], "t", "s1")
    target = cells(["T_cells", "B_cells", "NK_cells"], "v", "s2")
    config = ScanviSpecialistConfig(scanvi=ScanviConfig(n_hvg=None))
    seen = {}

    def fake_fit(self, adata):
        seen["adata"] = adata
        return None, FakeScanvi()

    monkeypatch.setattr(ScanviGroupSpecialist, "_fit_joint", fake_fit)
    probs = ScanviGroupSpecialist(config, np.array(["v0", "v2"])).fit_predict(train, target)

    adata = seen["adata"]
    assert adata.obs_names.tolist() == ["t0", "t2", "t3", "t4", "v0", "v2"]
    assert adata.obs["label"].cat.categories.tolist() == [*LYMPHOID_CONFUSION, "Unknown"]
    group = [CELL_TYPES.index(name) for name in LYMPHOID_CONFUSION]
    assert np.allclose(probs[[0, 2]][:, group].sum(axis=1), 1)
    assert np.allclose(probs[1], 0)

    gate = np.array([1.0, 0.0, 1.0])
    base = np.random.default_rng(0).dirichlet(np.ones(len(CELL_TYPES)), size=3)
    refined = refine_with_specialist(base, probs, LYMPHOID_CONFUSION, 1.0, gate)
    assert np.allclose(refined[1], base[1])
    assert np.allclose(refined[:, group].sum(axis=1), base[:, group].sum(axis=1))


def test_joint_anndata_keeps_the_main_model_layout():
    train = cells(["T_cells", "B_cells"], "t", "s1")
    target = cells(["NK_cells"], "v", "s2")
    adata = joint_anndata(train, target, np.arange(3), CELL_TYPES)
    assert adata.obs["label"].tolist() == ["T_cells", "B_cells", "Unknown"]
    assert adata.obs["label"].cat.categories.tolist() == [*CELL_TYPES, "Unknown"]
    assert adata.n_vars == 3


def test_cache_config_depends_on_the_gate_and_not_on_the_main_scanvi_keys():
    config = ScanviSpecialistConfig()
    one = scanvi_specialist_cache_config(config, np.array(["a", "b"]))
    other = scanvi_specialist_cache_config(config, np.array(["a"]))
    assert cache_key("scanvi_specialist", one, "x") != cache_key("scanvi_specialist", other, "x")
    # the main scANVI config keys are unaffected by the new module
    assert key_config(asdict(ScanviConfig()))["n_hvg"] == 2000
