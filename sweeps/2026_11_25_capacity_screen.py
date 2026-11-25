"""scANVI capacity screens on seeds 0-2, each paired with the default of the same seed.

Variants of the main scANVI (default: 2000 HVGs, 30 latent dimensions, batch
norm, negative binomial):

    hvg3000, hvg4000                 more highly variable genes
    arches_hvg2000/3000/4000         the scArches architecture (layer norm,
                                     encoder covariates, dropout 0.2) at each gene count
    zinb                             zero-inflated negative binomial likelihood
    balanced300, balanced1000        class-balanced scANVI training: at most K
                                     labelled cells per type in every epoch
                                     (`n_samples_per_label`)

The balanced variants are scored as they are and with the class prior
corrected back, p' proportional to p * pi_train / pi_eff (pi_eff the
labelled class mix of an epoch, min(n_c, K) / sum), per fold (`_prior`).

Each seed is scored as a one-seed pipeline with the entry script's
downstream steps (blend weight 0.8), as in 2026_11_23_scarches_norm, once as
it is and once with P7's endothelial cells kept at the default's predictions
(`_p7ref`). The cached arches_hvg2000 seeds come from 2026_11_24_arches_15_seeds.

    python sweeps/2026_11_25_capacity_screen.py <variant> ...
"""

import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
from run_submission import SubmissionConfig

from codebase.experiments.cross_validation import (
    OutOfFold,
    calibrate_out_of_fold,
    out_of_fold_predictions,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.seed_screen import (
    Downstream,
    blended,
    paired_gains,
    screen_scores,
    with_reference_p7_endothelial,
)
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig

CONFIG = SubmissionConfig()
BASE = ScanviConfig(n_hvg=2000, n_latent=30)
ARCHES = replace(
    BASE, use_batch_norm="none", use_layer_norm="both", encode_covariates=True, dropout_rate=0.2
)
VARIANTS = {
    "default": BASE,
    "hvg3000": replace(BASE, n_hvg=3000),
    "hvg4000": replace(BASE, n_hvg=4000),
    "arches_hvg2000": ARCHES,
    "arches_hvg3000": replace(ARCHES, n_hvg=3000),
    "arches_hvg4000": replace(ARCHES, n_hvg=4000),
    "zinb": replace(BASE, gene_likelihood="zinb"),
    "balanced300": replace(BASE, n_samples_per_label=300),
    "balanced1000": replace(BASE, n_samples_per_label=1000),
}
SEEDS = [0, 1, 2]
WEIGHT = 0.8


def prior_corrected(oof: OutOfFold, sc, cap: int) -> OutOfFold:
    """Undo the class-balanced sampling: p * pi_train / pi_eff, renormalised, per fold."""
    probs = oof.probs.copy()
    for fold_name, prior in oof.train_priors.items():
        mask = oof.fold == fold_name
        n_train = (~mask).sum()
        counts = prior * n_train
        effective = np.minimum(counts, cap)
        effective = effective / effective.sum()
        ratio = np.where(effective > 0, prior / np.where(effective > 0, effective, 1), 0)
        probs[mask] *= ratio
        probs[mask] /= probs[mask].sum(axis=1, keepdims=True)
    return OutOfFold(probs, oof.fold, oof.train_priors)


def main() -> None:
    pin_threads()
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    labels = sc.labels()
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
    variants = ["default", *[v for v in sys.argv[1:] if v != "default"]]
    reference = {}
    for variant in variants:
        for seed in SEEDS:
            config = replace(VARIANTS[variant], seed=seed)
            sweep.log.info(f"{variant}, seed {seed}")
            oof = out_of_fold_predictions(
                "scanvi",
                partial(ScanviAnnotator, config),
                asdict(config),
                sc,
                folds,
                seed,
                sweep.log.info,
            )
            versions = {"": oof}
            if config.n_samples_per_label is not None:
                versions["_prior"] = prior_corrected(oof, sc, config.n_samples_per_label)
            for tag, version in versions.items():
                scanvi_cells, _ = calibrate_out_of_fold(version, sc, "none")
                cells = downstream(
                    blended([scanvi_cells, logreg_cells], [WEIGHT, 1 - WEIGHT], labels)
                )
                reference.setdefault(seed, cells)
                for suffix, scored in {
                    "": cells,
                    "_p7ref": with_reference_p7_endothelial(cells, reference[seed], sc),
                }.items():
                    label = f"{variant}{tag}_seed{seed}{suffix}"
                    if sweep.is_done(label):
                        continue
                    metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, scored, CONFIG.bulk)
                    metrics.update(screen_scores(fold_scores))
                    correct = oof.probs.argmax(axis=1) == labels
                    metrics["scanvi_raw_accuracy"] = float(correct.mean())
                    sweep.record(
                        label, {**asdict(config), "variant": variant + tag}, metrics, fold_scores
                    )
                    sweep.log.info(
                        f"{label}: S {metrics['S_pooled']:.5f} w/o P7 "
                        f"{metrics['S_pooled_without_P7']:.5f} S_w {metrics['S_weighted']:.5f}"
                    )

    names = [
        v + t
        for v in variants
        if v != "default"
        for t in (["", "_prior"] if VARIANTS[v].n_samples_per_label else [""])
    ]
    for suffix in ["", "_p7ref"]:
        pairs = {
            name: [(f"{name}_seed{s}{suffix}", f"default_seed{s}") for s in SEEDS] for name in names
        }
        table = paired_gains(sweep.metrics_dir, pairs)
        table.to_csv(sweep.output_dir / f"paired{suffix}.csv", index=False)
        sweep.log.info(f"paired with the default{suffix}:\n" + table.to_string())
    sweep.summary(rank_by="S_pooled")


if __name__ == "__main__":
    main()
