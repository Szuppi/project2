"""A second specialist for NK vs T cells among CD3+ cytotoxic cells.

NK vs T inside the CD3+ cytotoxic gate is the largest remaining error
(3,970 training cells, 20.5 % NK, about 0.017 of S). The base is the current
best: 15 scANVI seeds, w 0.8, and the T/NK/Myofibroblast specialist (50 genes
per type, C 0.01, beta 0.25). The cytotoxic specialist then redistributes the
T + NK mass of the gated cells with weight beta * gate ("after"), or it
replaces the group specialist ("replace"). The mix is linear, as for the
group specialist, or geometric ("log", adds the log-odds). One temperature
is refit at the end, as in the entry script. Grid: gate (hard, soft, none) x
genes per type x identity modules x C x mode x pool x beta. Every
configuration is compared with the current best by the acceptance rule.
"""

import itertools
import json
from dataclasses import asdict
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
from codebase.features.io import load_bulk, load_single_cell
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
)

BASE = BlendConfig(n_scanvi_seeds=15, scanvi_weight=0.8)
GROUP = SpecialistConfig(
    group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False, C=0.01, seed=0
)
GROUP_BETA = 0.25
SEED = 0

GATES = ["hard", "soft", "none"]
GENES = [25, 50, 100]
MODULES = [False, True]
CS = [0.01, 0.1]
BETAS = [0.1, 0.25, 0.5, 0.75, 1.0]
MODES = ["after", "replace"]
POOLS = ["linear", "log"]


def label_of(mode: str, config: CytotoxicConfig, beta: float, pool: str = "linear") -> str:
    label = (
        f"{mode}_{config.gate}_g{config.n_genes_per_type}_mod{int(config.use_modules)}"
        f"_C{config.C:g}_beta{beta:g}"
    )
    return label if pool == "linear" else f"{label}_log"


def oof(name, model, config, sc, folds, log) -> np.ndarray:
    return out_of_fold_predictions(
        name, partial(model, config), asdict(config), sc, folds, SEED, log
    ).probs


def score_and_record(sweep, label, record, refined, sc, bulk, folds) -> None:
    labels = sc.labels()
    temperature = fit_temperature(refined, labels)
    cells = apply_temperature(refined, temperature)
    metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
    metrics["temperature"] = temperature
    sweep.record(label, record, metrics, fold_scores)
    run_dir = sweep.run_dir(label)
    np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
    bulk_pred.to_csv(run_dir / "oof_bulk.csv")
    confusion_table(cells, labels).to_csv(run_dir / "confusion.csv")
    sweep.log.info(
        f"{label}: S_pooled {metrics['S_pooled']:.4f} "
        f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f})"
    )


def evaluate(sweep, sc, bulk, folds) -> None:
    base, _ = blend_out_of_fold(BASE, sc, folds, sweep.log.info)
    group = oof("specialist", GroupSpecialist, GROUP, sc, folds, sweep.log.info)
    after_group = refine_with_specialist(base, group, GROUP.group, GROUP_BETA)
    if not sweep.is_done("current_best"):
        score_and_record(sweep, "current_best", asdict(GROUP), after_group, sc, bulk, folds)

    starts = {"after": after_group, "replace": base}
    for gate, genes, modules, C in itertools.product(GATES, GENES, MODULES, CS):
        config = CytotoxicConfig(
            gate=gate, n_genes_per_type=genes, use_modules=modules, C=C, seed=SEED
        )
        variants = list(itertools.product(MODES, POOLS, BETAS))
        if all(sweep.is_done(label_of(m, config, b, p)) for m, p, b in variants):
            continue
        sweep.log.info(f"cytotoxic specialist: {config}")
        specialist = oof("cytotoxic", CytotoxicSpecialist, config, sc, folds, sweep.log.info)
        weights = gate_weights(sc, gate)
        for mode, pool, beta in variants:
            label = label_of(mode, config, beta, pool)
            if sweep.is_done(label):
                continue
            refined = refine_with_specialist(starts[mode], specialist, NK_T, beta, weights, pool)
            record = {"mode": mode, "pool": pool, "beta": beta, **asdict(config)}
            score_and_record(sweep, label, record, refined, sc, bulk, folds)


def compare(sweep, summary) -> None:
    def folds_of(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    best_per_gate = summary[summary["label"] != "current_best"].groupby("gate").head(1)["label"]
    candidates = list(dict.fromkeys([*summary["label"].head(10), *best_per_gate]))
    comparison = {
        label: acceptance(folds_of(label), folds_of("current_best"))
        for label in candidates
        if label != "current_best"
    }
    (sweep.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    sweep.log.info("acceptance against current_best:\n" + json.dumps(comparison, indent=2))


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    evaluate(sweep, sc, bulk, folds)
    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_mean", "S_std"]
    sweep.log.info("top configurations:\n" + summary.head(15)[columns].to_string())
    compare(sweep, summary)


if __name__ == "__main__":
    main()
