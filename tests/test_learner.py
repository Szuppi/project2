from dataclasses import replace
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from codebase.experiments.pipeline import BulkModelConfig
from codebase.features.io import CELL_TYPES, BulkData, SingleCellData
from codebase.features.signature import fit_gene_bias, signature_matrix
from codebase.models.deconvolution.learner import LearnerConfig, PseudobulkLearner

N_GENES = 40


def _cells(samples: list[str], n_per_sample: int, seed: int) -> SingleCellData:
    rng = np.random.default_rng(seed)
    profiles = rng.gamma(1.0, 5.0, size=(len(CELL_TYPES), N_GENES))
    obs, rows = [], []
    for sample in samples:
        types = rng.integers(0, len(CELL_TYPES), size=n_per_sample)
        rows.append(rng.poisson(profiles[types]))
        obs += [
            {"sample": sample, "patient": "P" + sample[1:], "cell_type": CELL_TYPES[t]}
            for t in types
        ]
    obs = pd.DataFrame(obs, index=[f"c{i}" for i in range(len(obs))])
    adata = ad.AnnData(sp.csr_matrix(np.vstack(rows).astype(np.float32)), obs=obs)
    adata.var_names = [f"g{i}" for i in range(N_GENES)]
    return SingleCellData(adata)


def _bulks(sc: SingleCellData, seed: int) -> tuple[BulkData, dict]:
    rng = np.random.default_rng(seed)
    labels = np.eye(len(CELL_TYPES))[sc.labels()]
    counts, props, meta, signatures = {}, {}, {}, {}
    for sample in sorted(set(sc.samples)):
        mask = sc.samples == sample
        signature = signature_matrix(sc.adata.X[mask], labels[mask])
        for r in range(2):
            n = 50 + 10 * r
            p = rng.multinomial(n, np.full(len(CELL_TYPES), 1 / len(CELL_TYPES))) / n
            bulk_id = f"{sample}_{r}"
            counts[bulk_id] = rng.poisson(1000 * signature @ p)
            props[bulk_id] = p
            meta[bulk_id] = {"sample": sample, "patient": "P" + sample[1:]}
            signatures[bulk_id] = signature
    bulk = BulkData(
        pd.DataFrame(counts, index=sc.adata.var_names),
        pd.DataFrame.from_dict(meta, orient="index"),
        pd.DataFrame.from_dict(props, orient="index", columns=CELL_TYPES),
    )
    return bulk, signatures


def test_trimmed_bias_defaults_to_the_median_and_trim_zero_is_the_mean():
    sc = _cells(["s1", "s2"], 60, 0)
    bulk, signatures = _bulks(sc, 1)
    ids = bulk.metadata.index.tolist()
    median = fit_gene_bias(bulk, ids, signatures)
    log_ratios = []
    for b in ids:
        observed = bulk.counts[b].to_numpy(float)
        expected = signatures[b] @ bulk.proportions.loc[b].to_numpy()
        expected = expected / expected.sum() * observed.sum()
        log_ratios.append(np.log((observed + 1) / (expected + 1)))
    assert np.allclose(median, np.exp(np.median(log_ratios, axis=0)))
    assert np.allclose(
        fit_gene_bias(bulk, ids, signatures, 0.0), np.exp(np.mean(log_ratios, axis=0))
    )


def test_bulk_model_has_no_extra_members_by_default():
    config = BulkModelConfig()
    assert config.trimmed_bias_member is None and config.learner is None


def test_learner_predicts_proportions_and_is_deterministic():
    train = _cells(["s1", "s2"], 60, 2)
    bulk, signatures = _bulks(train, 3)
    target = _cells(["s5"], 50, 4)
    target_probs = np.random.default_rng(5).dirichlet(np.ones(len(CELL_TYPES)), size=50)
    deconvolver = SimpleNamespace(training_signatures_=signatures, bias_=np.ones(N_GENES))
    config = replace(LearnerConfig(), n_per_sample=16, epochs=2, seeds=(0,), hidden=(8,))
    target_bulk = bulk.subset(["s1_0", "s2_1"])
    first = PseudobulkLearner(config).fit(train, bulk, deconvolver, target, target_probs)
    second = PseudobulkLearner(config).fit(train, bulk, deconvolver, target, target_probs)
    a, b = first.predict(target_bulk), second.predict(target_bulk)
    assert np.allclose(a.sum(axis=1), 1)
    assert (a.to_numpy() >= 0).all()
    assert np.array_equal(a.to_numpy(), b.to_numpy())


def test_replicates_average_runs_with_shifted_seeds():
    train = _cells(["s1", "s2"], 60, 6)
    bulk, signatures = _bulks(train, 7)
    target = _cells(["s5"], 50, 8)
    target_probs = np.random.default_rng(9).dirichlet(np.ones(len(CELL_TYPES)), size=50)
    deconvolver = SimpleNamespace(training_signatures_=signatures, bias_=np.ones(N_GENES))
    config = replace(LearnerConfig(), n_per_sample=16, epochs=2, seeds=(0,), hidden=(8,))
    target_bulk = bulk.subset(["s1_0", "s2_1"])

    def predict(cfg):
        return (
            PseudobulkLearner(cfg)
            .fit(train, bulk, deconvolver, target, target_probs)
            .predict(target_bulk)
            .to_numpy()
        )

    both = predict(replace(config, replicates=2))
    first = predict(config)
    second = predict(replace(config, simulation_seed=1, seeds=(1,)))
    assert np.allclose(both, (first + second) / 2, atol=1e-6)
