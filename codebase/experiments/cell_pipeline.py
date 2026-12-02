"""The cell-annotation blend: seed-averaged scANVI + logistic regression, temperature-scaled.

Out of fold: raw scANVI probabilities of the seeds are averaged, each model is
temperature-scaled on the pooled out-of-fold predictions, the two are linearly
pooled with weight `scanvi_weight`, and a final temperature is fit on the
pool. On the test set the same steps are applied with the temperatures from
the out-of-fold fit and models refit on all training cells.

scANVI is transductive. In cross-validation each fit sees exactly one
unlabelled patient; on the test set it can either see all test cells at once
(`per_patient=False`) or be fit once per test patient (`per_patient=True`),
which mirrors the cross-validation setting.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from functools import partial

import numpy as np

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cross_validation import (
    OutOfFold,
    calibrate_out_of_fold,
    class_frequencies,
    fit_and_predict,
    out_of_fold_predictions,
    postprocess_cells,
)
from codebase.experiments.folds import Fold
from codebase.experiments.pipeline import blend
from codebase.features.cache import cached_arrays, cells_fingerprint
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.models.annotation.logreg import LogRegAnnotator, LogRegConfig
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig
from codebase.paths import PREDICTION_CACHE_DIR


@dataclass
class BlendConfig:
    logreg: LogRegConfig = field(
        default_factory=lambda: LogRegConfig(n_hvg=2000, C=1.0, standardise=True, seed=0)
    )
    scanvi: ScanviConfig = field(default_factory=lambda: ScanviConfig(n_hvg=2000, n_latent=30))
    n_scanvi_seeds: int = 1
    scanvi_weight: float = 0.6


def _scanvi_seed_configs(config: BlendConfig) -> list[ScanviConfig]:
    return [replace(config.scanvi, seed=seed) for seed in range(config.n_scanvi_seeds)]


def _oof(name: str, model: Callable, model_config, sc, folds, log) -> OutOfFold:
    return out_of_fold_predictions(
        name, partial(model, model_config), asdict(model_config), sc, folds, model_config.seed, log
    )


def blend_components_out_of_fold(
    config: BlendConfig, sc: SingleCellData, folds: list[Fold], log: Callable = print
) -> tuple[dict[str, np.ndarray], dict]:
    """Temperature-scaled out-of-fold probabilities of scANVI and logreg, and their temperatures."""
    logreg_cells, logreg_t = calibrate_out_of_fold(
        _oof("logreg", LogRegAnnotator, config.logreg, sc, folds, log), sc, "none"
    )
    seed_oofs = [
        _oof("scanvi", ScanviAnnotator, c, sc, folds, log) for c in _scanvi_seed_configs(config)
    ]
    averaged = OutOfFold(
        np.mean([o.probs for o in seed_oofs], axis=0), seed_oofs[0].fold, seed_oofs[0].train_priors
    )
    scanvi_cells, scanvi_t = calibrate_out_of_fold(averaged, sc, "none")
    components = {"scanvi": scanvi_cells, "logreg": logreg_cells}
    return components, {"logreg": logreg_t, "scanvi": scanvi_t}


def blend_out_of_fold(
    config: BlendConfig, sc: SingleCellData, folds: list[Fold], log: Callable = print
) -> tuple[np.ndarray, dict]:
    """Calibrated out-of-fold blend and the temperatures needed to reproduce it on new cells."""
    labels = sc.labels()
    components, temperatures = blend_components_out_of_fold(config, sc, folds, log)
    weights = [config.scanvi_weight, 1 - config.scanvi_weight]
    pooled = blend([components["scanvi"], components["logreg"]], weights)
    temperatures["blend"] = fit_temperature(pooled, labels)
    return apply_temperature(pooled, temperatures["blend"]), temperatures


def scanvi_test(
    config: BlendConfig,
    sc: SingleCellData,
    test_sc: SingleCellData,
    temperature: float,
    per_patient: bool = False,
) -> np.ndarray:
    """Seed-averaged, temperature-scaled scANVI probabilities of the test cells."""
    raws = [
        _scanvi_test_predictions(scanvi_config, sc, test_sc, per_patient)
        for scanvi_config in _scanvi_seed_configs(config)
    ]
    return apply_temperature(np.mean(raws, axis=0), temperature)


def blend_test(
    config: BlendConfig,
    sc: SingleCellData,
    test_sc: SingleCellData,
    temperatures: dict,
    per_patient: bool = False,
) -> np.ndarray:
    """Refit the blend's models on all training cells and predict the test cells."""
    train_prior = class_frequencies(sc.labels())
    _, raw = fit_and_predict(
        partial(LogRegAnnotator, config.logreg), sc, test_sc, config.logreg.seed
    )
    logreg_cells = postprocess_cells(
        raw, test_sc.samples, temperatures["logreg"], train_prior, "none"
    )

    scanvi_cells = scanvi_test(config, sc, test_sc, temperatures["scanvi"], per_patient)
    weights = [config.scanvi_weight, 1 - config.scanvi_weight]
    return apply_temperature(blend([scanvi_cells, logreg_cells], weights), temperatures["blend"])


def _scanvi_test_predictions(
    config: ScanviConfig, sc: SingleCellData, test_sc: SingleCellData, per_patient: bool
) -> np.ndarray:
    """Raw scANVI test probabilities of one seed, cached because a final fit takes minutes."""

    def compute():
        if not per_patient:
            _, probs = fit_and_predict(partial(ScanviAnnotator, config), sc, test_sc, config.seed)
            return {"probs": probs}
        probs = np.zeros((test_sc.adata.n_obs, len(CELL_TYPES)))
        for patient in np.unique(test_sc.patients):
            mask = test_sc.patients == patient
            _, probs[mask] = fit_and_predict(
                partial(ScanviAnnotator, config), sc, test_sc.subset(mask), config.seed
            )
        return {"probs": probs}

    cache_config = {**asdict(config), "per_patient": per_patient}
    fit_cells = cells_fingerprint(list(sc.adata.obs_names) + list(test_sc.adata.obs_names))
    return cached_arrays("scanvi_test", cache_config, fit_cells, compute, PREDICTION_CACHE_DIR)[
        "probs"
    ]
