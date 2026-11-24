"""Screening a scANVI change on a few seeds, each scored as a one-seed pipeline.

A change to scANVI is first compared with the cached default on the same few
seeds. Every seed is scored end to end: its scANVI out-of-fold probabilities
are temperature-scaled, blended with the logistic regression, temperature-
scaled again, refined by the specialists of the entry script and scored with
the bulk deconvolution. `LatentKeepingAnnotator` also stores the latent spaces
of every fit, so that heads on the latent can be tested without retraining.
"""

import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cross_validation import (
    OutOfFold,
    out_of_fold_predictions,
    summarise_folds,
)
from codebase.experiments.pipeline import blend
from codebase.experiments.test_similarity import TEST_SIMILARITY_WEIGHTS, weighted_pooled_score
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.models.annotation.cytotoxic import NK_T, CytotoxicSpecialist, gate_weights
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig
from codebase.models.annotation.specialist import (
    GroupSpecialist,
    refine_with_specialist,
    specialist_cache_config,
)

ENDOTHELIAL = CELL_TYPES.index("Endothelial_cells")
ESCALATION_GAIN = 0.001
# Vote shares of the predicted test T cells only (analyst cycle 1), which are largely free of
# the test composition and give P7, the main endothelial donor, less weight.
T_CELL_WEIGHTS = {"P1": 0.0401, "P2": 0.1343, "P3": 0.2298, "P4": 0.2887, "P7": 0.3071}


class LatentKeepingAnnotator(ScanviAnnotator):
    """scANVI that also stores both latent spaces, the training curves and the fit time."""

    def __init__(self, config: ScanviConfig, output_dir: Path):
        super().__init__(config)
        self.output_dir = output_dir

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        start = time.time()
        vae, scanvi, adata = self.fit_models(train, target)
        target_index = np.arange(train.adata.n_obs, train.adata.n_obs + target.adata.n_obs)
        probs = scanvi.predict(adata, indices=target_index, soft=True)[CELL_TYPES].to_numpy()
        seconds = time.time() - start

        (patient,) = np.unique(target.patients)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        latents = {"scanvi": scanvi.get_latent_representation(adata).astype(np.float32)}
        if vae is not None:
            latents["scvi"] = vae.get_latent_representation(adata).astype(np.float32)
        np.savez_compressed(
            self.output_dir / f"{patient}.npz",
            **latents,
            obs_names=np.asarray(adata.obs_names, dtype=str),
            n_train=train.adata.n_obs,
            probs=probs,
        )
        for name, model in [("scvi", vae), ("scanvi", scanvi)]:
            if model is None:
                continue
            history = pd.concat(model.history.values(), axis=1)
            history.to_csv(self.output_dir / f"{patient}_{name}_history.csv")
        (self.output_dir / f"{patient}_seconds.txt").write_text(f"{seconds:.1f}\n")
        return probs


def scanvi_out_of_fold(config: ScanviConfig, latent_dir: Path, sc, folds, log=print) -> OutOfFold:
    model = partial(LatentKeepingAnnotator, config, latent_dir)
    return out_of_fold_predictions("scanvi", model, asdict(config), sc, folds, config.seed, log)


class Downstream:
    """The steps after the blend in the entry script, applied to out-of-fold predictions.

    `config` is a SubmissionConfig of sweeps/run_submission.py: the group
    specialist (optionally with the stress feature) and, if set, the cytotoxic
    NK vs T specialist behind its gate, then one temperature.
    """

    def __init__(self, config, sc: SingleCellData, folds):
        self.config, self.labels = config, sc.labels()
        specialist = partial(
            GroupSpecialist, config.specialist, stress_feature=config.stress_feature
        )
        cache = specialist_cache_config(config.specialist, stress_feature=config.stress_feature)
        self.specialist = out_of_fold_predictions(
            "specialist", specialist, cache, sc, folds, config.specialist.seed
        ).probs
        self.cytotoxic = None
        if config.cytotoxic is not None:
            cytotoxic = partial(CytotoxicSpecialist, config.cytotoxic)
            self.cytotoxic = out_of_fold_predictions(
                "cytotoxic", cytotoxic, asdict(config.cytotoxic), sc, folds, config.cytotoxic.seed
            ).probs
            self.gate = gate_weights(sc, config.cytotoxic.gate)

    def __call__(self, base: np.ndarray) -> np.ndarray:
        config = self.config
        refined = refine_with_specialist(
            base, self.specialist, config.specialist.group, config.beta
        )
        if self.cytotoxic is not None:
            refined = refine_with_specialist(
                refined, self.cytotoxic, NK_T, config.cytotoxic_beta, self.gate
            )
        return apply_temperature(refined, fit_temperature(refined, self.labels))


def blended(members: list[np.ndarray], weights: list[float], labels: np.ndarray) -> np.ndarray:
    """Linear pool of temperature-scaled members with a temperature refit on the pool."""
    pooled = blend(members, weights)
    return apply_temperature(pooled, fit_temperature(pooled, labels))


def raw_diagnostics(probs: np.ndarray, sc: SingleCellData, fold_of_cell: np.ndarray) -> dict:
    """Raw scANVI accuracy overall, on P7 and on P7's endothelial cells (the unstable population)."""
    labels = sc.labels()
    correct = probs.argmax(axis=1) == labels
    p7 = fold_of_cell == "P7"
    return {
        "scanvi_raw_accuracy": float(correct.mean()),
        "scanvi_raw_accuracy_P7": float(correct[p7].mean()),
        "scanvi_raw_endothelial_accuracy_P7": float(correct[p7 & (labels == ENDOTHELIAL)].mean()),
    }


def with_reference_p7_endothelial(
    cells: np.ndarray, reference: np.ndarray, sc: SingleCellData
) -> np.ndarray:
    """`cells` with P7's endothelial cells set to the reference predictions.

    P7 holds 332 of the 369 labelled endothelial cells, so its fold trains on 37
    of them, a scarcity the test fits do not have. Scoring a change with these
    cells fixed shows how much of its effect is this cross-validation artefact.
    """
    p7_endothelial = (sc.patients == "P7") & (sc.labels() == ENDOTHELIAL)
    return np.where(p7_endothelial[:, None], reference, cells)


def screen_scores(fold_scores: pd.DataFrame) -> dict[str, float]:
    """S_pooled, S_pooled without P7, and the two test-similarity-weighted scores."""
    return {
        "S_pooled": summarise_folds(fold_scores)["S_pooled"],
        "S_pooled_without_P7": summarise_folds(fold_scores.drop(index="P7"))["S_pooled"],
        "S_weighted": weighted_pooled_score(fold_scores, TEST_SIMILARITY_WEIGHTS)["S_weighted"],
        "S_T_only": weighted_pooled_score(fold_scores, T_CELL_WEIGHTS)["S_weighted"],
    }


def paired_gains(metrics_dir: Path, pairs: dict[str, list[tuple[str, str]]]) -> pd.DataFrame:
    """Gains (baseline minus candidate) of every score for each (candidate, baseline) label pair.

    `pairs` maps a candidate name to its (candidate label, baseline label) pairs, one per seed.
    A candidate is escalated when its mean S_pooled gain reaches ESCALATION_GAIN, at least
    two seeds improve and the gain does not come from the P7 fold alone.
    """

    def scores(label):
        return screen_scores(pd.read_csv(metrics_dir / f"{label}_folds.csv", index_col=0))

    rows = []
    for name, label_pairs in pairs.items():
        gains = pd.DataFrame(
            [
                {key: scores(base)[key] - value for key, value in scores(candidate).items()}
                for candidate, base in label_pairs
            ]
        )
        row = {"candidate": name, "n_seeds": len(gains)}
        row.update({f"S_pooled_gain_{i}": g for i, g in enumerate(gains["S_pooled"])})
        row.update({f"mean_{key}_gain": float(gains[key].mean()) for key in gains.columns})
        row["seeds_improved"] = int((gains["S_pooled"] > 0).sum())
        row["seeds_improved_without_P7"] = int((gains["S_pooled_without_P7"] > 0).sum())
        row["escalate"] = bool(
            row["mean_S_pooled_gain"] >= ESCALATION_GAIN
            and row["seeds_improved"] >= 2
            and row["mean_S_pooled_without_P7_gain"] > 0
        )
        rows.append(row)
    return pd.DataFrame(rows)
