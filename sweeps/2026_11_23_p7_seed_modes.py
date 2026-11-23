"""Why some scANVI seeds fail on P7: the P7 fold retrained for all 15 seeds, with its internals kept.

In 2026_11_21_scanvi_15_seeds the seeds 6, 9 and 12 reached only .927-.949
accuracy on P7 (others .963-.972). The cached probabilities only show the
outcome, so the P7 fold is refit here exactly as in the cross-validation
(same seeding, same configuration). For every seed we keep the training
curves of scVI and scANVI, the latent representations of both models, the
ELBO and reconstruction error on the held-out (unlabelled) cells, and check
that the predictions reproduce the cached ones.

The held-out endothelial cells are then located in each latent space: their
distance to the labelled Endothelial and Myofibroblast centroids and the
labels of their nearest labelled neighbours.
"""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from codebase.experiments.cross_validation import out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.seeding import set_global_seed
from codebase.experiments.sweep import Sweep
from codebase.features.io import CELL_TYPES, load_single_cell
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig

SCANVI_CONFIG = ScanviConfig(n_hvg=2000, n_latent=30)
SEEDS = list(range(15))
FOLD = "P7"
N_NEIGHBOURS = 15
ENDOTHELIAL = CELL_TYPES.index("Endothelial_cells")
MYOFIBROBLASTS = CELL_TYPES.index("Myofibroblasts")


def label_free_scores(model, adata, indices: np.ndarray) -> dict[str, float]:
    reconstruction = model.get_reconstruction_error(adata, indices=indices)
    return {
        "elbo": float(model.get_elbo(adata, indices=indices)),
        "reconstruction": float(sum(reconstruction.values())),
    }


def fit_seed(sweep, sc, fold, seed: int) -> None:
    out = sweep.run_dir(f"seed{seed}")
    if (out / "scores.json").exists():
        return
    val = fold.val_cells(sc)
    train, target = sc.subset(~val), sc.subset(val)
    config = replace(SCANVI_CONFIG, seed=seed)

    set_global_seed(seed)
    vae, scanvi, adata = ScanviAnnotator(config).fit_models(train, target)
    target_index = np.arange(train.adata.n_obs, adata.n_obs)
    train_index = np.arange(train.adata.n_obs)
    probs = scanvi.predict(adata, indices=target_index, soft=True)[CELL_TYPES].to_numpy()

    cached = out_of_fold_predictions(
        "scanvi", lambda: None, asdict(config), sc, leave_one_patient_out(sc), seed
    ).probs[val]
    labels = sc.labels()[val]
    scores = {
        "seed": seed,
        "accuracy": float((probs.argmax(axis=1) == labels).mean()),
        "max_abs_diff_to_cache": float(np.abs(probs - cached).max()),
    }
    for name, model in [("scvi", vae), ("scanvi", scanvi)]:
        for part, index in [("target", target_index), ("train", train_index)]:
            for key, value in label_free_scores(model, adata, index).items():
                scores[f"{name}_{key}_{part}"] = value
        history = pd.concat(model.history.values(), axis=1)
        history.to_csv(out / f"{name}_history.csv")
        scores[f"{name}_final_elbo_train"] = float(history["elbo_train"].iloc[-1])
    if "train_classification_loss" in scanvi.history:
        scores["scanvi_final_classification_loss"] = float(
            scanvi.history["train_classification_loss"].iloc[-1, 0]
        )

    np.savez_compressed(
        out / "latent.npz",
        scvi=vae.get_latent_representation(adata).astype(np.float32),
        scanvi=scanvi.get_latent_representation(adata).astype(np.float32),
        probs=probs,
    )
    (out / "scores.json").write_text(json.dumps(scores, indent=2))
    sweep.log.info(json.dumps(scores))


def locate_endothelial(sweep, sc, fold) -> pd.DataFrame:
    """Where the held-out endothelial cells sit relative to the labelled cells, per seed and space."""
    val = fold.val_cells(sc)
    labels = sc.labels()
    train_labels, target_labels = labels[~val], labels[val]
    target_samples = sc.samples[val]
    n_train = int((~val).sum())
    rows = []
    for seed in SEEDS:
        stored = np.load(sweep.output_dir / f"seed{seed}" / "latent.npz")
        predicted = stored["probs"].argmax(axis=1)
        for space in ["scvi", "scanvi"]:
            latent = stored[space]
            train_latent, target_latent = latent[:n_train], latent[n_train:]
            endo = target_latent[target_labels == ENDOTHELIAL]
            centroid = {
                t: train_latent[train_labels == t].mean(axis=0)
                for t in (ENDOTHELIAL, MYOFIBROBLASTS)
            }
            to_endo = np.linalg.norm(endo - centroid[ENDOTHELIAL], axis=1)
            to_myo = np.linalg.norm(endo - centroid[MYOFIBROBLASTS], axis=1)
            neighbours = NearestNeighbors(n_neighbors=N_NEIGHBOURS).fit(train_latent)
            _, index = neighbours.kneighbors(endo)
            neighbour_labels = train_labels[index]
            rows.append(
                {
                    "seed": seed,
                    "space": space,
                    "endothelial_accuracy": float(
                        (predicted[target_labels == ENDOTHELIAL] == ENDOTHELIAL).mean()
                    ),
                    "endothelial_accuracy_s7": float(
                        (
                            predicted[(target_labels == ENDOTHELIAL) & (target_samples == "s7")]
                            == ENDOTHELIAL
                        ).mean()
                    ),
                    "median_dist_endothelial": float(np.median(to_endo)),
                    "median_dist_myofibroblasts": float(np.median(to_myo)),
                    "share_closer_to_endothelial": float((to_endo < to_myo).mean()),
                    "knn_share_endothelial": float((neighbour_labels == ENDOTHELIAL).mean()),
                    "knn_share_myofibroblasts": float((neighbour_labels == MYOFIBROBLASTS).mean()),
                    "knn_share_fibroblasts": float(
                        (neighbour_labels == CELL_TYPES.index("Fibroblasts")).mean()
                    ),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(sweep.output_dir / "endothelial_location.csv", index=False)
    return table


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc = load_single_cell("train")
    fold = next(f for f in leave_one_patient_out(sc) if f.name == FOLD)
    for seed in SEEDS:
        sweep.log.info(f"seed {seed}")
        fit_seed(sweep, sc, fold, seed)

    scores = pd.DataFrame(
        [json.loads((sweep.output_dir / f"seed{s}" / "scores.json").read_text()) for s in SEEDS]
    )
    scores.to_csv(sweep.output_dir / "scores.csv", index=False)
    sweep.log.info("label-free scores per seed:\n" + scores.to_string())
    location = locate_endothelial(sweep, sc, fold)
    sweep.log.info("held-out endothelial cells in the latent spaces:\n" + location.to_string())


if __name__ == "__main__":
    main()
