"""Classifier heads on the scVI and scANVI latent spaces as extra blend members.

2026_11_23_kl_warmup stores, for every trained fold, the latent
representations of the training and the held-out cells. Here a multinomial
logistic regression (standardised latent, lbfgs) and a distance-weighted kNN
are fit on the training cells' latent coordinates and predict the held-out
cells, which gives out-of-fold probabilities without retraining scVI. Each head
is temperature-scaled like the other models and added to the one-seed blend of
2026_11_23_kl_warmup (scANVI seed s + logistic regression, then the C 0.01
specialist at beta 0.25, all temperatures refit) with weight h, the other two
members keeping their ratio.

Run with the KL variant whose latents to use as the first argument and the
seeds as the remaining ones.
"""

import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codebase.experiments.calibration import apply_temperature, fit_temperature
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
from codebase.models.annotation.logreg import LogRegAnnotator, LogRegConfig
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)
from codebase.paths import SWEEP_OUTPUT_DIR

LATENT_DIR = SWEEP_OUTPUT_DIR / "2026_11_23_kl_warmup" / "latents"
LOGREG = LogRegConfig(n_hvg=2000, C=1.0, standardise=True, seed=0)
SPECIALIST = SpecialistConfig(
    group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False, C=0.01
)
BETA = 0.25
SCANVI_WEIGHTS = [0.6, 0.8]
HEAD_WEIGHTS = [0.0, 0.1, 0.2, 0.3]
HEADS = {
    "lr_C0.1": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=0)
    ),
    "lr_C1": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=0)
    ),
    "knn15": lambda: KNeighborsClassifier(n_neighbors=15, weights="distance"),
    "knn30": lambda: KNeighborsClassifier(n_neighbors=30, weights="distance"),
}
SPACES = ["scvi", "scanvi"]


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


def main() -> None:
    variant, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    labels = sc.labels()
    logreg = out_of_fold_predictions(
        "logreg", partial(LogRegAnnotator, LOGREG), asdict(LOGREG), sc, folds, LOGREG.seed
    )
    logreg_cells, _ = calibrate_out_of_fold(logreg, sc, "none")
    specialist = out_of_fold_predictions(
        "specialist", partial(GroupSpecialist, SPECIALIST), asdict(SPECIALIST), sc, folds, 0
    ).probs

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
                        if head_weight == 0 and (space, head_name) != (SPACES[0], "lr_C1"):
                            continue
                        label = f"{variant}_seed{seed}_{space}_{head_name}_w{weight}_h{head_weight}"
                        if sweep.is_done(label):
                            continue
                        rest = 1 - head_weight
                        pooled = blend(
                            [scanvi_cells, logreg_cells, head_cells],
                            [weight * rest, (1 - weight) * rest, head_weight],
                        )
                        base = apply_temperature(pooled, fit_temperature(pooled, labels))
                        refined = refine_with_specialist(base, specialist, SPECIALIST.group, BETA)
                        cells = apply_temperature(refined, fit_temperature(refined, labels))
                        metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, cells)
                        metrics.update(weighted_pooled_score(fold_scores, TEST_SIMILARITY_WEIGHTS))
                        metrics["head_raw_accuracy"] = head_accuracy
                        config = {
                            "variant": variant,
                            "seed": seed,
                            "space": space,
                            "head": head_name if head_weight > 0 else "none",
                            "scanvi_weight": weight,
                            "head_weight": head_weight,
                            "beta": BETA,
                        }
                        sweep.record(label, config, metrics, fold_scores)
                        sweep.log.info(
                            f"{label}: S_pooled {metrics['S_pooled']:.5f} "
                            f"S_weighted {metrics['S_weighted']:.5f} head acc {head_accuracy:.4f}"
                        )
    sweep.summary(rank_by="S_pooled")


if __name__ == "__main__":
    main()
