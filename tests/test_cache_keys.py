from dataclasses import asdict, replace

from codebase.features.cache import cache_key, key_config
from codebase.models.annotation.scanvi import ScanviConfig

# ScanviConfig as it was before the KL warm-up options existed
OLD_SCANVI_FIELDS = [
    "n_hvg",
    "n_latent",
    "n_layers",
    "gene_likelihood",
    "scvi_epochs",
    "scanvi_epochs",
    "batch_size",
    "seed",
    "unlabelled_pool",
]


def test_default_kl_warmup_keeps_the_old_key():
    config = asdict(ScanviConfig())
    old = {name: config[name] for name in OLD_SCANVI_FIELDS}
    assert key_config(config) == old
    assert cache_key("scanvi_test", config, "cells") == cache_key("scanvi_test", old, "cells")


def test_changed_options_change_the_key():
    default = asdict(ScanviConfig())
    for changed in [
        {"scanvi_kl_warmup": None},
        {"scvi_kl_warmup": 100},
        {"use_batch_norm": "none", "use_layer_norm": "both"},
        {"encode_covariates": True},
        {"dropout_rate": 0.2},
        {"mapping": "query"},
        {"mapping": "query", "query_epochs": 200},
        {"n_samples_per_label": 300},
        {"classification_ratio": 100},
        {"linear_classifier": True},
    ]:
        config = asdict(replace(ScanviConfig(), **changed))
        assert cache_key("scanvi_test", config, "cells") != cache_key(
            "scanvi_test", default, "cells"
        )
