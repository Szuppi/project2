"""How many genes the T/NK/Myofibroblast specialist should see.

The specialist has only been tried with 50 and 100 genes per type (on the
5-seed base). Here, on the current base (15 scANVI seeds, w 0.8), it gets
50 to 1000 genes per type, the 2000 HVGs of the base logistic regression, or
every gene. With thousands of standardised genes and only 343 Myofibroblasts
among the group's training cells, the L2 strength that suits 50 genes per type
may be too weak, so C is swept for every gene set. Every configuration is
compared with the current one (50 genes per type, C 0.1, beta 0.25) by the
acceptance rule.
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
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)

BASE = BlendConfig(n_scanvi_seeds=15, scanvi_weight=0.8)
GENE_SETS = [50, 100, 200, 500, 1000, "hvg", "all"]
CS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
BETAS = [0.1, 0.25, 0.4, 0.55]
SEED = 0
CURRENT_BEST = (50, 0.1, 0.25)


def label_of(genes: int | str, C: float, beta: float) -> str:
    return f"g{genes}_C{C:g}_beta{beta:g}"


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    base, _ = blend_out_of_fold(BASE, sc, folds, sweep.log.info)
    for genes, C in itertools.product(GENE_SETS, CS):
        config = SpecialistConfig(
            group=LYMPHOID_CONFUSION, n_genes_per_type=genes, use_modules=False, C=C, seed=SEED
        )
        sweep.log.info(f"specialist: genes {genes}, C {C:g}")
        specialist = out_of_fold_predictions(
            "specialist",
            partial(GroupSpecialist, config),
            asdict(config),
            sc,
            folds,
            SEED,
            sweep.log.info,
        ).probs
        for beta in BETAS:
            label = label_of(genes, C, beta)
            if sweep.is_done(label):
                continue
            refined = refine_with_specialist(base, specialist, config.group, beta)
            temperature = fit_temperature(refined, labels)
            cells = apply_temperature(refined, temperature)
            metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
            metrics["temperature"] = temperature
            record = {"genes": str(genes), "C": C, "beta": beta, **asdict(BASE)}
            sweep.record(label, record, metrics, fold_scores)
            run_dir = sweep.run_dir(label)
            np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
            bulk_pred.to_csv(run_dir / "oof_bulk.csv")
            confusion_table(cells, labels).to_csv(run_dir / "confusion.csv")
            sweep.log.info(
                f"{label}: S_pooled {metrics['S_pooled']:.4f} "
                f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f})"
            )


def compare(sweep, summary) -> None:
    def folds_of(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    baseline = label_of(*CURRENT_BEST)
    best_per_gene_set = summary.groupby("genes", sort=False).head(1)["label"]
    candidates = list(dict.fromkeys([*summary["label"].head(10), *best_per_gene_set]))
    comparison = {
        label: acceptance(folds_of(label), folds_of(baseline))
        for label in candidates
        if label != baseline
    }
    (sweep.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    sweep.log.info(f"acceptance against {baseline}:\n" + json.dumps(comparison, indent=2))


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    evaluate(sweep, sc, bulk, folds)
    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_mean", "S_std"]
    sweep.log.info("top configurations:\n" + summary.head(15)[columns].to_string())
    best_per_gene_set = summary.groupby("genes", sort=False).head(1)
    sweep.log.info("best per gene set:\n" + best_per_gene_set[columns].to_string())
    compare(sweep, summary)


if __name__ == "__main__":
    main()
