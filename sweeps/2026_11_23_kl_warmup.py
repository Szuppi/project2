"""Completing the KL warm-up of scVI and scANVI, screened on three seeds.

scvi-tools warms the KL term up over 400 epochs by default. Our scVI runs 200
epochs and ends at KL weight 0.5; scANVI fine-tuning starts a new training
plan, so its KL weight only rises from 0 to 0.07 over its 30 epochs, and the
regularisation of the unlabelled cells is almost off. Variants:

    default              warm-up 400 / 400 (the current model, cached)
    scanvi_none          scANVI at full KL weight from its first epoch
    scvi100              scVI warm-up over 100 epochs, then 100 at full weight
    scvi100_scanvi_none  both of the above
    scvi400ep            scVI trained 400 epochs, so the default warm-up completes

Screening protocol: scANVI seeds 0, 1, 2, each scored end to end as a one-seed
pipeline (scANVI seed s blended with the logistic regression at w 0.6, the
one-seed optimum, and w 0.8; then the C 0.01 group specialist at beta 0.25,
all temperatures refit) and compared with the same seed of the default. A
variant is escalated to 15 seeds only if the mean paired gain in S_pooled is
at least 0.001 and at least two of the three seeds improve.

The P7 fold is also refit for the seeds 6 and 9, which flip P7's endothelial
cells to Myofibroblasts in the default model; they are reported separately
and do not count for the escalation. Seed 0 is refit on P7 a second time to
check that the training reproduces exactly.

For every trained fold the scVI and scANVI latent representations of all
cells (training cells first) are kept, for classifier heads on the latent.

The paired comparison is repeated with the downstream steps of the current
run_submission.py (labels ending in `_entry`), and once more with P7's
endothelial cells kept at the default's predictions of the same seed
(`_entry_p7ref`), which removes the P7 endothelial cross-validation artefact.
The escalation rule also requires that the gain does not come from the P7
fold alone.

Run with the variants to train as arguments (all if none are given). With
`retrain_default` the default model's screened seeds are trained once more,
only to store their latents; their predictions must equal the cached ones.
"""

import json
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from run_submission import SubmissionConfig

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cross_validation import (
    OutOfFold,
    calibrate_out_of_fold,
    out_of_fold_predictions,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import blend, score_pipeline
from codebase.experiments.seed_screen import (
    ENDOTHELIAL,
    Downstream,
    LatentKeepingAnnotator,
    blended,
    paired_gains,
    raw_diagnostics,
    screen_scores,
    with_reference_p7_endothelial,
)
from codebase.experiments.seeding import set_global_seed
from codebase.experiments.sweep import Sweep
from codebase.experiments.test_similarity import TEST_SIMILARITY_WEIGHTS, weighted_pooled_score
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator, LogRegConfig
from codebase.models.annotation.scanvi import ScanviConfig
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)

BASE = ScanviConfig(n_hvg=2000, n_latent=30)
VARIANTS = {
    "default": BASE,
    "scanvi_none": replace(BASE, scanvi_kl_warmup=None),
    "scvi100": replace(BASE, scvi_kl_warmup=100),
    "scvi100_scanvi_none": replace(BASE, scvi_kl_warmup=100, scanvi_kl_warmup=None),
    "scvi400ep": replace(BASE, scvi_epochs=400),
}
LOGREG = LogRegConfig(n_hvg=2000, C=1.0, standardise=True, seed=0)
SPECIALIST = SpecialistConfig(
    group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False, C=0.01
)
BETA = 0.25
SCREEN_SEEDS = [0, 1, 2]
DIAGNOSTIC_SEEDS = [6, 9]
SCANVI_WEIGHTS = [0.6, 0.8]
DIAGNOSTIC_FOLD = "P7"


def scanvi_oof(sweep, variant: str, seed: int, sc, folds) -> OutOfFold:
    config = replace(VARIANTS[variant], seed=seed)
    latent_dir = sweep.output_dir / "latents" / variant / f"seed{seed}"
    model = partial(LatentKeepingAnnotator, config, latent_dir)
    return out_of_fold_predictions("scanvi", model, asdict(config), sc, folds, seed, sweep.log.info)


def score_seed(sweep, variant, seed, sc, bulk, folds, logreg_cells, specialist) -> None:
    labels = sc.labels()
    oof = scanvi_oof(sweep, variant, seed, sc, folds)
    scanvi_cells, _ = calibrate_out_of_fold(oof, sc, "none")
    for weight in SCANVI_WEIGHTS:
        label = f"{variant}_seed{seed}_w{weight}"
        if sweep.is_done(label):
            continue
        pooled = blend([scanvi_cells, logreg_cells], [weight, 1 - weight])
        base = apply_temperature(pooled, fit_temperature(pooled, labels))
        refined = refine_with_specialist(base, specialist, SPECIALIST.group, BETA)
        cells = apply_temperature(refined, fit_temperature(refined, labels))
        metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, cells)
        metrics.update(weighted_pooled_score(fold_scores, TEST_SIMILARITY_WEIGHTS))
        metrics.update(raw_diagnostics(oof.probs, sc, oof.fold))
        config = {"variant": variant, "seed": seed, "scanvi_weight": weight, "beta": BETA}
        sweep.record(label, {**asdict(VARIANTS[variant]), **config}, metrics, fold_scores)
        sweep.log.info(
            f"{label}: S_pooled {metrics['S_pooled']:.5f} S_weighted {metrics['S_weighted']:.5f} "
            f"P7 acc {metrics['scanvi_raw_accuracy_P7']:.4f} "
            f"P7 endothelial {metrics['scanvi_raw_endothelial_accuracy_P7']:.3f}"
        )


def p7_diagnostic(sweep, variant: str, seed: int, sc, folds) -> dict:
    """Raw P7 accuracy of one seed, refit on the P7 fold alone unless the variant is cached."""
    fold = next(f for f in folds if f.name == DIAGNOSTIC_FOLD)
    val = fold.val_cells(sc)
    labels = sc.labels()[val]
    out = sweep.run_dir(f"p7_diagnostic/{variant}/seed{seed}")
    config = replace(VARIANTS[variant], seed=seed)
    if variant == "default":
        probs = out_of_fold_predictions(
            "scanvi", lambda: None, asdict(config), sc, folds, seed
        ).probs[val]
    elif (out / f"{DIAGNOSTIC_FOLD}.npz").exists():
        with np.load(out / f"{DIAGNOSTIC_FOLD}.npz") as stored:
            probs = stored["probs"]
    else:
        set_global_seed(seed)
        probs = LatentKeepingAnnotator(config, out).fit_predict(sc.subset(~val), sc.subset(val))
    correct = probs.argmax(axis=1) == labels
    result = {
        "variant": variant,
        "seed": seed,
        "accuracy_P7": float(correct.mean()),
        "endothelial_accuracy_P7": float(correct[labels == ENDOTHELIAL].mean()),
        "endothelial_to_myofibroblasts": int(
            (
                probs[labels == ENDOTHELIAL].argmax(axis=1) == CELL_TYPES.index("Myofibroblasts")
            ).sum()
        ),
    }
    if seed in SCREEN_SEEDS and variant != "default":
        screened = scanvi_oof(sweep, variant, seed, sc, folds).probs[val]
        result["max_abs_diff_to_screen"] = float(np.abs(probs - screened).max())
    return result


def paired_comparison(sweep, suffix: str = "") -> pd.DataFrame:
    pairs = {
        f"{variant}_w{weight}": [
            (f"{variant}_seed{seed}_w{weight}{suffix}", f"default_seed{seed}_w{weight}{suffix}")
            for seed in SCREEN_SEEDS
        ]
        for variant in VARIANTS
        if variant != "default"
        for weight in SCANVI_WEIGHTS
        if sweep.is_done(f"{variant}_seed{SCREEN_SEEDS[-1]}_w{weight}{suffix}")
    }
    table = paired_gains(sweep.metrics_dir, pairs)
    table.to_csv(sweep.output_dir / f"paired_comparison{suffix}.csv", index=False)
    return table


def rescore_with_entry_downstream(sweep, sc, bulk, folds) -> None:
    """Score every screened seed again with the downstream steps of the current run_submission.py."""
    config = SubmissionConfig()
    downstream = Downstream(config, sc, folds)
    logreg = config.blend.logreg
    logreg_oof = out_of_fold_predictions(
        "logreg", partial(LogRegAnnotator, logreg), asdict(logreg), sc, folds, logreg.seed
    )
    logreg_cells, _ = calibrate_out_of_fold(logreg_oof, sc, "none")
    labels = sc.labels()
    reference = {}
    for variant, variant_config in VARIANTS.items():
        for seed in SCREEN_SEEDS:
            if not sweep.is_done(f"{variant}_seed{seed}_w{SCANVI_WEIGHTS[-1]}"):
                continue
            oof = scanvi_oof(sweep, variant, seed, sc, folds)
            scanvi_cells, _ = calibrate_out_of_fold(oof, sc, "none")
            for weight in SCANVI_WEIGHTS:
                base = blended([scanvi_cells, logreg_cells], [weight, 1 - weight], labels)
                cells = downstream(base)
                if variant == "default":
                    reference[seed, weight] = cells
                versions = {
                    "_entry": cells,
                    "_entry_p7ref": with_reference_p7_endothelial(
                        cells, reference[seed, weight], sc
                    ),
                }
                for suffix, version in versions.items():
                    label = f"{variant}_seed{seed}_w{weight}{suffix}"
                    if sweep.is_done(label):
                        continue
                    metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, version, config.bulk)
                    metrics.update(screen_scores(fold_scores))
                    metrics.update(raw_diagnostics(oof.probs, sc, oof.fold))
                    record = {"variant": variant, "seed": seed, "scanvi_weight": weight}
                    sweep.record(label, {**asdict(variant_config), **record}, metrics, fold_scores)
                    sweep.log.info(f"{label}: S_pooled {metrics['S_pooled']:.5f}")


def retrain_default(sweep, sc, folds) -> None:
    """Retrain the cached default seeds with latent storage and check they reproduce the cache."""
    for seed in SCREEN_SEEDS:
        config = replace(BASE, seed=seed)
        latent_dir = sweep.output_dir / "latents" / "default" / f"seed{seed}"
        cached = out_of_fold_predictions(
            "scanvi", lambda: None, asdict(config), sc, folds, seed
        ).probs
        for fold in folds:
            if (latent_dir / f"{fold.name}.npz").exists():
                continue
            val = fold.val_cells(sc)
            set_global_seed(seed)
            model = LatentKeepingAnnotator(config, latent_dir)
            probs = model.fit_predict(sc.subset(~val), sc.subset(val))
            diff = float(np.abs(probs - cached[val]).max())
            sweep.log.info(f"default seed {seed} fold {fold.name}: max abs diff to cache {diff}")
            if diff != 0:
                raise RuntimeError(f"default seed {seed} fold {fold.name} does not reproduce")


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    if sys.argv[1:] == ["retrain_default"]:
        retrain_default(sweep, sc, folds)
        return
    variants = sys.argv[1:] or list(VARIANTS)

    logreg = out_of_fold_predictions(
        "logreg", partial(LogRegAnnotator, LOGREG), asdict(LOGREG), sc, folds, LOGREG.seed
    )
    logreg_cells, _ = calibrate_out_of_fold(logreg, sc, "none")
    specialist = out_of_fold_predictions(
        "specialist", partial(GroupSpecialist, SPECIALIST), asdict(SPECIALIST), sc, folds, 0
    ).probs

    for variant in ["default", *[v for v in variants if v != "default"]]:
        for seed in SCREEN_SEEDS:
            sweep.log.info(f"{variant}, seed {seed}")
            score_seed(sweep, variant, seed, sc, bulk, folds, logreg_cells, specialist)
        diagnostics = [p7_diagnostic(sweep, variant, s, sc, folds) for s in [0, *DIAGNOSTIC_SEEDS]]
        path = sweep.output_dir / "p7_diagnostic" / f"{variant}.json"
        path.write_text(json.dumps(diagnostics, indent=2))
        sweep.log.info(f"P7 diagnostic {variant}: {json.dumps(diagnostics)}")

    table = paired_comparison(sweep)
    sweep.log.info("paired comparison with the default:\n" + table.to_string())
    rescore_with_entry_downstream(sweep, sc, bulk, folds)
    for suffix in ["_entry", "_entry_p7ref"]:
        table = paired_comparison(sweep, suffix)
        sweep.log.info(f"paired comparison{suffix}:\n" + table.to_string())


if __name__ == "__main__":
    main()
