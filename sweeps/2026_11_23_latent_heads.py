"""Classifier heads on the scVI and scANVI latent spaces as extra blend members.

2026_11_23_kl_warmup stores, for every trained fold, the latent
representations of the training and the held-out cells. Here a distance-
weighted kNN or a multinomial logistic regression (standardised latent,
lbfgs) is fit on the training cells' latent coordinates and predicts the
held-out cells, which gives out-of-fold probabilities without retraining
scVI. Each head is temperature-scaled like the other models and added to the
one-seed blend (scANVI seed s + logistic regression) with weight h, the other
two members keeping their ratio. The downstream steps are those of
run_submission.py: the group specialist with the stress feature, the
cytotoxic NK vs T specialist, all temperatures refit.

The pre-registered comparison is kNN k 30 on the scANVI latent at h 0.3
against h 0 (the same seed without a head). As a check of the downstream
steps, the cached 15-seed default blend is scored with them as well; it must
give the out-of-fold score of run_submission.py.

Run with the KL variant whose latents to use as the first argument and the
seeds as the remaining ones.
"""

import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from run_submission import SubmissionConfig
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import blend_out_of_fold
from codebase.experiments.cross_validation import (
    OutOfFold,
    calibrate_out_of_fold,
    class_frequencies,
    out_of_fold_predictions,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import blend, score_pipeline
from codebase.experiments.sweep import Sweep
from codebase.experiments.test_similarity import TEST_SIMILARITY_WEIGHTS, weighted_pooled_score
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.models.annotation.cytotoxic import NK_T, CytotoxicSpecialist, gate_weights
from codebase.models.annotation.logreg import LogRegAnnotator
from codebase.models.annotation.specialist import (
    GroupSpecialist,
    refine_with_specialist,
    specialist_cache_config,
)
from codebase.paths import SWEEP_OUTPUT_DIR

LATENT_DIR = SWEEP_OUTPUT_DIR / "2026_11_23_kl_warmup" / "latents"
CONFIG = SubmissionConfig()
SCANVI_WEIGHTS = [0.6, 0.8]
HEAD_WEIGHTS = [0.0, 0.1, 0.2, 0.3]
HEADS = {
    "knn15": lambda: KNeighborsClassifier(n_neighbors=15, weights="distance"),
    "knn30": lambda: KNeighborsClassifier(n_neighbors=30, weights="distance"),
    "lr_C1": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=0)
    ),
}
SPACES = ["scanvi", "scvi"]


class Downstream:
    """The steps of run_submission.py after the blend, on out-of-fold predictions."""

    def __init__(self, sc, folds):
        self.sc, self.folds, self.labels = sc, folds, sc.labels()
        specialist = partial(
            GroupSpecialist, CONFIG.specialist, stress_feature=CONFIG.stress_feature
        )
        cache = specialist_cache_config(CONFIG.specialist, stress_feature=CONFIG.stress_feature)
        self.specialist = out_of_fold_predictions(
            "specialist", specialist, cache, sc, folds, CONFIG.specialist.seed
        ).probs
        cytotoxic = partial(CytotoxicSpecialist, CONFIG.cytotoxic)
        self.cytotoxic = out_of_fold_predictions(
            "cytotoxic", cytotoxic, asdict(CONFIG.cytotoxic), sc, folds, CONFIG.cytotoxic.seed
        ).probs
        self.gate = gate_weights(sc, CONFIG.cytotoxic.gate)

    def __call__(self, base: np.ndarray) -> np.ndarray:
        refined = refine_with_specialist(
            base, self.specialist, CONFIG.specialist.group, CONFIG.beta
        )
        refined = refine_with_specialist(
            refined, self.cytotoxic, NK_T, CONFIG.cytotoxic_beta, self.gate
        )
        return apply_temperature(refined, fit_temperature(refined, self.labels))


def head_out_of_fold(sc, folds, latent_dir: Path, space: str, head) -> tuple[OutOfFold, OutOfFold]:
    """Out-of-fold head probabilities and the stored scANVI probabilities of the same fits."""
    labels = sc.labels()
    head_probs = np.zeros((sc.adata.n_obs, len(CELL_TYPES)))
    scanvi_probs = np.zeros_like(head_probs)
    fold_of_cell = np.empty(sc.adata.n_obs, dtype=object)
    priors = {}
    for fold in folds:
        val = fold.val_cells(sc)
        fold_of_cell[val] = fold.name
        priors[fold.name] = class_frequencies(labels[~val])
        with np.load(latent_dir / f"{fold.name}.npz") as stored:
            n_train = int(stored["n_train"])
            names = stored["obs_names"]
            latent = stored[space]
            scanvi_probs[val] = stored["probs"]
        n_val = int(val.sum())
        expected = np.concatenate([sc.adata.obs_names[~val], sc.adata.obs_names[val]])
        if not np.array_equal(names[: n_train + n_val], expected):
            raise ValueError(f"cell order of {latent_dir / fold.name} does not match")
        model = head().fit(latent[:n_train], labels[~val])
        predicted = model.predict_proba(latent[n_train : n_train + n_val])
        head_probs[np.flatnonzero(val)[:, None], model.classes_[None, :]] = predicted
    return OutOfFold(head_probs, fold_of_cell, priors), OutOfFold(
        scanvi_probs, fold_of_cell, priors
    )


def score(sweep, label, config, cells, sc, bulk, folds, extra=None) -> None:
    metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, cells, CONFIG.bulk)
    metrics.update(weighted_pooled_score(fold_scores, TEST_SIMILARITY_WEIGHTS))
    metrics.update(extra or {})
    sweep.record(label, config, metrics, fold_scores)
    sweep.log.info(
        f"{label}: S_pooled {metrics['S_pooled']:.5f} S_weighted {metrics['S_weighted']:.5f}"
    )


def main() -> None:
    variant, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    labels = sc.labels()
    downstream = Downstream(sc, folds)

    if not sweep.is_done("reference_15_seeds"):
        base, _ = blend_out_of_fold(CONFIG.blend, sc, folds, sweep.log.info)
        score(
            sweep, "reference_15_seeds", {"variant": "reference"}, downstream(base), sc, bulk, folds
        )

    logreg = out_of_fold_predictions(
        "logreg",
        partial(LogRegAnnotator, CONFIG.blend.logreg),
        asdict(CONFIG.blend.logreg),
        sc,
        folds,
        CONFIG.blend.logreg.seed,
    )
    logreg_cells, _ = calibrate_out_of_fold(logreg, sc, "none")

    for seed in seeds:
        latent_dir = LATENT_DIR / variant / f"seed{seed}"
        for space in SPACES:
            for head_name, head in HEADS.items():
                head_oof, scanvi_oof = head_out_of_fold(sc, folds, latent_dir, space, head)
                head_cells, _ = calibrate_out_of_fold(head_oof, sc, "none")
                scanvi_cells, _ = calibrate_out_of_fold(scanvi_oof, sc, "none")
                head_accuracy = float((head_oof.probs.argmax(axis=1) == labels).mean())
                for weight in SCANVI_WEIGHTS:
                    for head_weight in HEAD_WEIGHTS:
                        if head_weight == 0 and (space, head_name) != (SPACES[0], "knn30"):
                            continue
                        head_label = head_name if head_weight > 0 else "none"
                        label = (
                            f"{variant}_seed{seed}_{space}_{head_label}_w{weight}_h{head_weight}"
                        )
                        if sweep.is_done(label):
                            continue
                        rest = 1 - head_weight
                        pooled = blend(
                            [scanvi_cells, logreg_cells, head_cells],
                            [weight * rest, (1 - weight) * rest, head_weight],
                        )
                        base = apply_temperature(pooled, fit_temperature(pooled, labels))
                        config = {
                            "variant": variant,
                            "seed": seed,
                            "space": space,
                            "head": head_label,
                            "scanvi_weight": weight,
                            "head_weight": head_weight,
                        }
                        extra = {"head_raw_accuracy": head_accuracy}
                        score(sweep, label, config, downstream(base), sc, bulk, folds, extra)
    sweep.summary(rank_by="S_pooled")


if __name__ == "__main__":
    main()
