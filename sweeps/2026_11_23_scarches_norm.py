"""scArches-style normalisation in scVI and scANVI, screened on three seeds.

With batch norm the encoding of a cell depends on the other cells of its
mini-batch, and so on the composition of the unlabelled pool; scArches
replaces it with layer norm, feeds the batch covariate to the encoder and
uses dropout 0.2. Variants, each on top of the default model:

    default         batch norm in encoder and decoder (cached)
    layer_norm      layer norm instead of batch norm
    layer_norm_cov  layer norm + encode_covariates
    arches          layer norm + encode_covariates + dropout 0.2
    query100        the arches model trained on the training cells only, then mapped
                    to the held-out patient (scArches query mapping, 100 epochs
                    without weight decay)
    query200        the same with 200 query epochs

Each of the seeds 0, 1, 2 is scored as a one-seed pipeline with the downstream
steps of run_submission.py (blend weight w 0.6 and 0.8) and compared with the
same seed of the default, once as it is and once with P7's endothelial cells
kept at the default's predictions (`_p7ref`, the cross-validation artefact of
P7 holding nearly all labelled endothelial cells removed). A variant is escalated to 15 seeds only if the mean
paired gain in S_pooled is at least 0.001, at least two of three seeds
improve and the gain does not come from the P7 fold alone.

Pool check: with batch norm, adding the Kaggle test cells to the unlabelled
pool of the cross-validation fits cost 0.024 S_pooled (2026_11_21_scanvi_test_pool).
Seed 0 of `arches` is also trained with that pool; if the damage mostly
disappears, the batch-norm explanation holds.
"""

import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from run_submission import SubmissionConfig

from codebase.experiments.cross_validation import calibrate_out_of_fold, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.seed_screen import (
    Downstream,
    blended,
    paired_gains,
    raw_diagnostics,
    scanvi_out_of_fold,
    screen_scores,
    with_reference_p7_endothelial,
)
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator
from codebase.models.annotation.scanvi import ScanviConfig

CONFIG = SubmissionConfig()
BASE = ScanviConfig(n_hvg=2000, n_latent=30)
LAYER_NORM = {"use_batch_norm": "none", "use_layer_norm": "both"}
ARCHES = replace(BASE, **LAYER_NORM, encode_covariates=True, dropout_rate=0.2)
VARIANTS = {
    "default": BASE,
    "layer_norm": replace(BASE, **LAYER_NORM),
    "layer_norm_cov": replace(BASE, **LAYER_NORM, encode_covariates=True),
    "arches": ARCHES,
    "query100": replace(ARCHES, mapping="query", query_epochs=100),
    "query200": replace(ARCHES, mapping="query", query_epochs=200),
}
POOL_CHECK = ["default", "arches"]
SEEDS = [0, 1, 2]
SCANVI_WEIGHTS = [0.6, 0.8]


def score_seed(sweep, label_prefix, config, sc, bulk, folds, inputs, record, reference):
    """Score one seed; `reference` holds the default's cells per (seed, weight) for the P7 check."""
    logreg_cells, downstream = inputs
    labels = sc.labels()
    latent_dir = sweep.output_dir / "latents" / label_prefix
    oof = scanvi_out_of_fold(config, latent_dir, sc, folds, sweep.log.info)
    scanvi_cells, _ = calibrate_out_of_fold(oof, sc, "none")
    for weight in SCANVI_WEIGHTS:
        base = blended([scanvi_cells, logreg_cells], [weight, 1 - weight], labels)
        cells = downstream(base)
        reference.setdefault((config.seed, weight), cells)
        versions = {
            "": cells,
            "_p7ref": with_reference_p7_endothelial(cells, reference[config.seed, weight], sc),
        }
        for suffix, version in versions.items():
            label = f"{label_prefix}_w{weight}{suffix}"
            if sweep.is_done(label):
                continue
            metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, version, CONFIG.bulk)
            metrics.update(screen_scores(fold_scores))
            metrics.update(raw_diagnostics(oof.probs, sc, oof.fold))
            sweep.record(
                label, {**asdict(config), **record, "scanvi_weight": weight}, metrics, fold_scores
            )
            sweep.log.info(
                f"{label}: S_pooled {metrics['S_pooled']:.5f} "
                f"S_weighted {metrics['S_weighted']:.5f} "
                f"P7 endothelial {metrics['scanvi_raw_endothelial_accuracy_P7']:.3f}"
            )


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    downstream = Downstream(CONFIG, sc, folds)
    logreg_config = CONFIG.blend.logreg
    logreg = out_of_fold_predictions(
        "logreg",
        partial(LogRegAnnotator, logreg_config),
        asdict(logreg_config),
        sc,
        folds,
        logreg_config.seed,
    )
    logreg_cells, _ = calibrate_out_of_fold(logreg, sc, "none")
    args = (sc, bulk, folds, (logreg_cells, downstream))
    reference = {}

    for variant, base_config in VARIANTS.items():
        for seed in SEEDS:
            sweep.log.info(f"{variant}, seed {seed}")
            config = replace(base_config, seed=seed)
            record = {"variant": variant, "pool": "target"}
            score_seed(sweep, f"{variant}_seed{seed}", config, *args, record, reference)

    for variant in POOL_CHECK:
        sweep.log.info(f"{variant}, seed 0, test cells in the pool")
        config = replace(VARIANTS[variant], seed=0, unlabelled_pool="target_and_test")
        record = {"variant": f"{variant}_test_pool", "pool": "target_and_test"}
        score_seed(sweep, f"{variant}_test_pool_seed0", config, *args, record, reference)

    summary = sweep.summary(rank_by="S_pooled")
    for suffix in ["", "_p7ref"]:
        pairs = {
            f"{variant}_w{weight}": [
                (f"{variant}_seed{seed}_w{weight}{suffix}", f"default_seed{seed}_w{weight}")
                for seed in SEEDS
            ]
            for variant in VARIANTS
            if variant != "default"
            for weight in SCANVI_WEIGHTS
        }
        table = paired_gains(sweep.metrics_dir, pairs)
        table.to_csv(sweep.output_dir / f"paired_comparison{suffix}.csv", index=False)
        sweep.log.info(f"paired comparison with the default{suffix}:\n" + table.to_string())
    pool = summary.set_index("label")["S_pooled"]
    damage = {
        variant: float(pool[f"{variant}_test_pool_seed0_w0.8"] - pool[f"{variant}_seed0_w0.8"])
        for variant in POOL_CHECK
    }
    (sweep.output_dir / "pool_damage.json").write_text(json.dumps(damage, indent=2))
    sweep.log.info(f"S_pooled cost of the test cells in the pool (seed 0, w 0.8): {damage}")


if __name__ == "__main__":
    main()
