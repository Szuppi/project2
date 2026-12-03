"""Pretrained CellTypist scores as a third model of the blend and as specialist features.

CellTypist (Immune_All_Low, optionally with Immune_All_High; v2) is a fixed
logistic regression, so its decision scores for training and test cells use
none of our labels. A logistic regression from those scores to our nine types
is fit out of fold by patient, temperature-scaled on the pooled out-of-fold
predictions, and pooled with scANVI and logreg with weight w (scANVI and
logreg keep their 0.8 / 0.2 ratio). The pool then goes through the blend
temperature, the group specialist and the cytotoxic specialist as in the best
pipeline of the stress sweep (group specialist with the within-sample z-scored
stress feature, cytotoxic specialist unchanged), with one temperature at the
end. The decision scores are also tried as extra features of the cytotoxic
specialist. The reference is that pipeline (w = 0, no CellTypist features).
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
from codebase.experiments.cell_pipeline import BlendConfig, blend_components_out_of_fold
from codebase.experiments.cross_validation import calibrate_out_of_fold, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.metrics import confusion_table
from codebase.experiments.pipeline import blend, score_pipeline
from codebase.experiments.sweep import Sweep
from codebase.experiments.test_similarity import TEST_SIMILARITY_WEIGHTS, weighted_pooled_score
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.celltypist_stack import CellTypistStack, CellTypistStackConfig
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
GROUP_BETA = 0.25
CYTOTOXIC = CytotoxicConfig(gate="soft", n_genes_per_type=50, use_modules=False, C=0.1, seed=0)
CYTOTOXIC_BETA = 0.25
SEED = 0

STACKS = [
    CellTypistStackConfig(models=("Immune_All_Low",), C=C, seed=SEED) for C in [0.01, 0.1, 1.0]
] + [CellTypistStackConfig(models=("Immune_All_Low", "Immune_All_High"), C=0.1, seed=SEED)]
CELLTYPIST_WEIGHTS = [0.0, 0.1, 0.2, 0.3]
CYTOTOXIC_FEATURES = [(), ("Immune_All_Low",)]
REFERENCE = "ct-none_w0_cytofeat0"


def stack_name(config: CellTypistStackConfig) -> str:
    models = "+".join(m.removeprefix("Immune_All_").lower() for m in config.models)
    return f"{models}_C{config.C:g}"


def oof(name, model, config, sc, folds, log):
    return out_of_fold_predictions(
        name, partial(model, config), asdict(config), sc, folds, SEED, log
    )


def score_and_record(sweep, label, record, refined, sc, bulk, folds) -> None:
    labels = sc.labels()
    temperature = fit_temperature(refined, labels)
    cells = apply_temperature(refined, temperature)
    metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
    metrics["temperature"] = temperature
    metrics.update(weighted_pooled_score(fold_scores, TEST_SIMILARITY_WEIGHTS))
    sweep.record(label, record, metrics, fold_scores)
    run_dir = sweep.run_dir(label)
    np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
    bulk_pred.to_csv(run_dir / "oof_bulk.csv")
    confusion_table(cells, labels).to_csv(run_dir / "confusion.csv")
    sweep.log.info(
        f"{label}: S_pooled {metrics['S_pooled']:.4f} "
        f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f}), "
        f"S_weighted {metrics['S_weighted']:.4f}"
    )


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    log = sweep.log.info
    components, _ = blend_components_out_of_fold(BASE, sc, folds, log)
    group = out_of_fold_predictions(
        "specialist",
        partial(GroupSpecialist, GROUP, stress_feature=True),
        specialist_cache_config(GROUP, stress_feature=True),
        sc,
        folds,
        SEED,
        log,
    ).probs
    weights = gate_weights(sc, CYTOTOXIC.gate)
    cytotoxics = {
        bool(models): oof(
            "cytotoxic",
            CytotoxicSpecialist,
            replace(CYTOTOXIC, celltypist_models=models),
            sc,
            folds,
            log,
        ).probs
        for models in CYTOTOXIC_FEATURES
    }
    stacks = {"none": None}
    for config in STACKS:
        log(f"CellTypist stack: {config}")
        stacks[stack_name(config)], _ = calibrate_out_of_fold(
            oof("celltypist_stack", CellTypistStack, config, sc, folds, log), sc, "none"
        )
        accuracy = (stacks[stack_name(config)].argmax(axis=1) == labels).mean()
        log(f"  {stack_name(config)}: out-of-fold accuracy {accuracy:.4f}")

    for (name, stack), w, cyto_features in itertools.product(
        stacks.items(), CELLTYPIST_WEIGHTS, [False, True]
    ):
        if (stack is None) != (w == 0):
            continue
        label = f"ct-{name}_w{w:g}_cytofeat{int(cyto_features)}"
        if sweep.is_done(label):
            continue
        parts = [components["scanvi"], components["logreg"]]
        mix = [BASE.scanvi_weight, 1 - BASE.scanvi_weight]
        if stack is not None:
            parts.append(stack)
            mix = [(1 - w) * m for m in mix] + [w]
        pooled = blend(parts, mix)
        cells = apply_temperature(pooled, fit_temperature(pooled, labels))
        refined = refine_with_specialist(cells, group, GROUP.group, GROUP_BETA)
        refined = refine_with_specialist(
            refined, cytotoxics[cyto_features], NK_T, CYTOTOXIC_BETA, weights
        )
        record = {"stack": name, "celltypist_weight": w, "cytotoxic_celltypist": cyto_features}
        score_and_record(sweep, label, record, refined, sc, bulk, folds)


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
