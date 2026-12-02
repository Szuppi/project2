"""The two specialists without the dissociation-stress genes, or with a stress feature.

Stressed T-like cells labelled Myofibroblasts are the second largest error
(Myofibroblast -> T). The group specialist ranks its genes within T, NK and
Myofibroblasts, so stress genes dominate its Myofibroblast genes; the
question is whether it separates T from Myofibroblasts better on the
remaining genes (the base keeps the stress signal), and whether the NK vs T
specialist gains when sample-specific stress genes cannot enter. The stress
lists are the O'Flanagan et al. 2019 core set (401 genes of our panel) and
the 19 curated genes of the stress module (`codebase/features/stress.py`).
The opposite direction is tested as well: the stress score of the curated
genes, z-scored within each sample, added as one feature, since a high
stress score is what marks the cells labelled Myofibroblasts.

Pipeline as in the cytotoxic specialist sweep: blend, group specialist
(50 genes per type, C 0.01), then the cytotoxic specialist with its best
setting from that sweep, one temperature at the end. Grid: stress variant of the
group specialist x stress variant of the cytotoxic specialist x group beta.
The reference is the best configuration of the cytotoxic specialist sweep.
"""

import itertools
import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.acceptance import acceptance
from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import BlendConfig, blend_out_of_fold
from codebase.experiments.cross_validation import out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.metrics import confusion_table
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.sweep import Sweep
from codebase.experiments.test_similarity import TEST_SIMILARITY_WEIGHTS, weighted_pooled_score
from codebase.features.io import load_bulk, load_single_cell
from codebase.features.stress import stress_genes
from codebase.models.annotation.cytotoxic import (
    NK_T,
    CytotoxicConfig,
    CytotoxicSpecialist,
    gate_weights,
)
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
    specialist_cache_config,
)

BASE = BlendConfig(n_scanvi_seeds=15, scanvi_weight=0.8)
GROUP = SpecialistConfig(
    group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False, C=0.01, seed=0
)
CYTOTOXIC = CytotoxicConfig(gate="soft", n_genes_per_type=50, use_modules=False, C=0.1, seed=0)
CYTOTOXIC_BETA = 0.25
SEED = 0

# Stress handling of a specialist: nothing changed, a stress list removed from
# its genes, or the within-sample z-scored stress score added as a feature.
VARIANTS = ["none", "drop-curated", "drop-oflanagan2019", "zstress"]
GROUP_BETAS = [0.25, 0.4, 0.55]
REFERENCE = "group-none_cyto-none_gbeta0.25"


def excluded(variant: str) -> tuple[str, ...]:
    return stress_genes(variant.removeprefix("drop-")) if variant.startswith("drop-") else ()


def group_oof(variant: str, sc, folds, log) -> np.ndarray:
    genes, stress_feature = excluded(variant), variant == "zstress"
    config = specialist_cache_config(GROUP, genes, stress_feature)
    model = partial(GroupSpecialist, GROUP, excluded_genes=genes, stress_feature=stress_feature)
    return out_of_fold_predictions("specialist", model, config, sc, folds, SEED, log).probs


def cytotoxic_oof(variant: str, sc, folds, log) -> np.ndarray:
    config = replace(
        CYTOTOXIC, excluded_genes=excluded(variant), stress_feature=variant == "zstress"
    )
    return out_of_fold_predictions(
        "cytotoxic", partial(CytotoxicSpecialist, config), asdict(config), sc, folds, SEED, log
    ).probs


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    base, _ = blend_out_of_fold(BASE, sc, folds, sweep.log.info)
    weights = gate_weights(sc, CYTOTOXIC.gate)
    groups = {v: group_oof(v, sc, folds, sweep.log.info) for v in VARIANTS}
    cytotoxics = {v: cytotoxic_oof(v, sc, folds, sweep.log.info) for v in VARIANTS}
    for group_variant, cyto_variant, group_beta in itertools.product(
        VARIANTS, VARIANTS, GROUP_BETAS
    ):
        label = f"group-{group_variant}_cyto-{cyto_variant}_gbeta{group_beta:g}"
        if sweep.is_done(label):
            continue
        refined = refine_with_specialist(base, groups[group_variant], GROUP.group, group_beta)
        refined = refine_with_specialist(
            refined, cytotoxics[cyto_variant], NK_T, CYTOTOXIC_BETA, weights
        )
        temperature = fit_temperature(refined, labels)
        cells = apply_temperature(refined, temperature)
        metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
        metrics["temperature"] = temperature
        metrics.update(weighted_pooled_score(fold_scores, TEST_SIMILARITY_WEIGHTS))
        record = {"group": group_variant, "cytotoxic": cyto_variant, "group_beta": group_beta}
        sweep.record(label, record, metrics, fold_scores)
        run_dir = sweep.run_dir(label)
        np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
        bulk_pred.to_csv(run_dir / "oof_bulk.csv")
        confusion = confusion_table(cells, labels)
        confusion.to_csv(run_dir / "confusion.csv")
        sweep.log.info(
            f"{label}: S_pooled {metrics['S_pooled']:.4f} "
            f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f}), "
            f"S_weighted {metrics['S_weighted']:.4f}; "
            f"Myo->T {confusion.loc['Myofibroblasts', 'T_cells']}, "
            f"T->Myo {confusion.loc['T_cells', 'Myofibroblasts']}, "
            f"NK->T {confusion.loc['NK_cells', 'T_cells']}, "
            f"T->NK {confusion.loc['T_cells', 'NK_cells']}"
        )


def compare(sweep, summary) -> None:
    def folds_of(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    comparison = {
        label: acceptance(folds_of(label), folds_of(REFERENCE))
        for label in summary["label"]
        if label != REFERENCE
    }
    (sweep.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    sweep.log.info(f"acceptance against {REFERENCE}:\n" + json.dumps(comparison, indent=2))


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    evaluate(sweep, sc, bulk, folds)
    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_weighted"]
    sweep.log.info("configurations:\n" + summary[columns].to_string())
    compare(sweep, summary)


if __name__ == "__main__":
    main()
