"""The scArches architecture (layer norm, encoder covariates, dropout 0.2) on 15 scANVI seeds.

In 2026_11_23_scarches_norm the `arches` variant passed the screening rule at
blend weight 0.8 (mean paired gain 0.0014 on seeds 0-2, two of three seeds
better, gain on the folds without P7 0.0013). Here all 15 seeds are trained
(seeds 0-2 are cached), the 15-seed average goes through the pipeline of
s2_dev_best (sweeps/named_submissions.py), the blend weight and the group
specialist's beta are re-checked coarsely, and every configuration is compared
with the current best (the default architecture, w 0.8, beta 0.25) by the
acceptance rule.

Each configuration is scored once more with P7's endothelial cells kept at
the current best's predictions (`_p7ref`), which removes the P7 endothelial
cross-validation artefact. The latent spaces of every fit are stored.
"""

import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from named_submissions import s2_dev_best

from codebase.experiments.acceptance import acceptance
from codebase.experiments.cell_pipeline import BlendConfig, blend_out_of_fold
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.seed_screen import (
    Downstream,
    scanvi_out_of_fold,
    screen_scores,
    with_reference_p7_endothelial,
)
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.scanvi import ScanviConfig

ARCHES = ScanviConfig(
    n_hvg=2000,
    n_latent=30,
    use_batch_norm="none",
    use_layer_norm="both",
    encode_covariates=True,
    dropout_rate=0.2,
)
N_SEEDS = 15
SCANVI_WEIGHTS = [0.7, 0.8, 0.9]
BETAS = [0.1, 0.25, 0.4, 0.55, 0.7]
# the current best's architecture at the larger betas, for a like-for-like comparison
DEFAULT_BETAS = [0.4, 0.55, 0.7]
CURRENT_BEST = "current_best"


def score(sweep, label, record, cells, sc, bulk, folds, config) -> None:
    metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, cells, config.bulk)
    metrics.update(screen_scores(fold_scores))
    sweep.record(label, record, metrics, fold_scores)
    np.savez_compressed(sweep.run_dir(label) / "oof_cells.npz", probs=cells)
    sweep.log.info(
        f"{label}: S_pooled {metrics['S_pooled']:.5f} without P7 "
        f"{metrics['S_pooled_without_P7']:.5f} S_weighted {metrics['S_weighted']:.5f} "
        f"T-only {metrics['S_T_only']:.5f}"
    )


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)

    for seed in range(N_SEEDS):
        sweep.log.info(f"arches, seed {seed}")
        latent_dir = sweep.output_dir / "latents" / f"seed{seed}"
        scanvi_out_of_fold(replace(ARCHES, seed=seed), latent_dir, sc, folds, sweep.log.info)

    best = s2_dev_best()
    best_base, _ = blend_out_of_fold(best.blend, sc, folds, sweep.log.info)
    best_cells = Downstream(best, sc, folds)(best_base)
    if not sweep.is_done(CURRENT_BEST):
        score(sweep, CURRENT_BEST, {"architecture": "default"}, best_cells, sc, bulk, folds, best)

    for beta in DEFAULT_BETAS:
        label = f"default_w0.8_beta{beta:g}"
        if not sweep.is_done(label):
            config = replace(best, beta=beta)
            cells = Downstream(config, sc, folds)(best_base)
            score(
                sweep,
                label,
                {"architecture": "default", "beta": beta},
                cells,
                sc,
                bulk,
                folds,
                config,
            )

    for weight, beta in itertools.product(SCANVI_WEIGHTS, BETAS):
        config = replace(
            best,
            blend=BlendConfig(n_scanvi_seeds=N_SEEDS, scanvi_weight=weight, scanvi=ARCHES),
            beta=beta,
        )
        label = f"arches_w{weight}_beta{beta:g}"
        if sweep.is_done(f"{label}_p7ref"):
            continue
        base, _ = blend_out_of_fold(config.blend, sc, folds, sweep.log.info)
        cells = Downstream(config, sc, folds)(base)
        record = {"architecture": "arches", "scanvi_weight": weight, "beta": beta}
        score(sweep, label, record, cells, sc, bulk, folds, config)
        p7ref = with_reference_p7_endothelial(cells, best_cells, sc)
        score(sweep, f"{label}_p7ref", record, p7ref, sc, bulk, folds, config)

    summary = sweep.summary(rank_by="S_pooled")

    def fold_scores(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    reference = fold_scores(CURRENT_BEST)
    comparison = {
        label: acceptance(fold_scores(label), reference)
        for label in summary["label"]
        if label != CURRENT_BEST
    }
    (sweep.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    columns = ["label", "S_pooled", "S_pooled_without_P7", "S_weighted", "S_T_only"]
    sweep.log.info("configurations:\n" + summary[columns].to_string())
    sweep.log.info(f"acceptance against {CURRENT_BEST}:\n" + json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
