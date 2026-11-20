"""Step 3: hierarchical refinement of the cell blend by a group specialist.

The base is the best cell blend (seed-averaged scANVI + logistic regression).
A specialist logistic regression is trained on the training cells of a group
of easily confused types, on genes ranked by Wilcoxon one-vs-rest within the
group, optionally with curated module scores (stress, cytotoxic, T-cell, NK
receptor, stromal). It redistributes the base model's group mass with
strength beta; beta = 0 is the base. Every configuration is scored end to end
with the best W-CLS bulk model.

Groups: T/NK/Myofibroblasts (the stress-high "Myofibroblasts" are T-like
cells), and the same plus Fibroblasts (the stromal "Myofibroblasts").
"""

import itertools
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import BlendConfig, blend_out_of_fold, blend_test
from codebase.experiments.cross_validation import fit_and_predict, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.metrics import confusion_table
from codebase.experiments.pipeline import BulkModelConfig, deconvolve_test, score_pipeline
from codebase.experiments.submission import write_submission
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)

BASE = BlendConfig(n_scanvi_seeds=1, scanvi_weight=0.6)
GROUPS = {"lym": LYMPHOID_CONFUSION, "lymfib": LYMPHOID_CONFUSION + ("Fibroblasts",)}
N_GENES = [50, 100]
USE_MODULES = [False, True]
BETAS = [0.0, 0.1, 0.25, 0.4, 0.55]


def label_of(group: str, n_genes: int, modules: bool, beta: float) -> str:
    if beta == 0:
        return "base"
    return f"{group}_g{n_genes}_mod{int(modules)}_beta{beta:g}"


def refined_cells(base, specialist_probs, group, beta, labels):
    refined = refine_with_specialist(base, specialist_probs, group, beta)
    temperature = fit_temperature(refined, labels)
    return apply_temperature(refined, temperature), temperature


def evaluate(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    base, _ = blend_out_of_fold(BASE, sc, folds, sweep.log.info)
    grid = itertools.product(GROUPS.items(), N_GENES, USE_MODULES)
    for (group_name, group), n_genes, modules in grid:
        config = SpecialistConfig(group=group, n_genes_per_type=n_genes, use_modules=modules)
        oof = out_of_fold_predictions(
            "specialist", partial(GroupSpecialist, config), asdict(config), sc, folds, 0
        )
        for beta in BETAS:
            label = label_of(group_name, n_genes, modules, beta)
            if sweep.is_done(label):
                continue
            cells, temperature = refined_cells(base, oof.probs, group, beta, labels)
            metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
            metrics["temperature"] = temperature
            record = {
                "group": group_name,
                "n_genes_per_type": n_genes,
                "use_modules": modules,
                "beta": beta,
                **asdict(BASE),
            }
            sweep.record(label, record, metrics, fold_scores)
            run_dir = sweep.run_dir(label)
            np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
            bulk_pred.to_csv(run_dir / "oof_bulk.csv")
            confusion_table(cells, labels).to_csv(run_dir / "confusion.csv")
            sweep.log.info(
                f"{label}: S_pooled {metrics['S_pooled']:.4f} "
                f"(cell {metrics['cell_term_pooled']:.4f}, bulk {metrics['bulk_term_pooled']:.4f})"
            )


def fit_final(sweep, sc, bulk, folds, best: dict) -> None:
    label = best["label"]
    sweep.log.info(f"final fit of {label}")
    labels = sc.labels()
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    base_oof, temperatures = blend_out_of_fold(BASE, sc, folds, sweep.log.info)
    cells = blend_test(BASE, sc, test_sc, temperatures)
    final_fit = {"base": asdict(BASE), "base_temperatures": temperatures}

    beta = float(best["beta"])
    if beta > 0:
        group = GROUPS[best["group"]]
        config = SpecialistConfig(
            group=group,
            n_genes_per_type=int(best["n_genes_per_type"]),
            use_modules=bool(best["use_modules"]),
        )
        oof = out_of_fold_predictions(
            "specialist", partial(GroupSpecialist, config), asdict(config), sc, folds, 0
        )
        _, temperature = refined_cells(base_oof, oof.probs, group, beta, labels)
        _, specialist_test = fit_and_predict(partial(GroupSpecialist, config), sc, test_sc, 0)
        cells = apply_temperature(
            refine_with_specialist(cells, specialist_test, group, beta), temperature
        )
        final_fit["specialist"] = {**asdict(config), "beta": beta, "temperature": temperature}

    bulk_config = BulkModelConfig()
    bulk_pred = deconvolve_test(sc, bulk, test_sc, cells, test_bulk, bulk_config)
    final_fit["bulk"] = asdict(bulk_config)
    run_dir = sweep.run_dir(label)
    (run_dir / "final_fit.json").write_text(json.dumps(final_fit, indent=2, default=str))
    np.savez_compressed(run_dir / "test_cells.npz", probs=cells)
    write_submission(
        test_sc.adata.obs_names.tolist(),
        cells,
        test_bulk.metadata.index.tolist(),
        bulk_pred.to_numpy(),
        run_dir / "submission.csv",
    )
    sweep.log.info(f"submission written to {run_dir / 'submission.csv'}")


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    evaluate(sweep, sc, bulk, folds)
    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled", "S_mean", "S_std"]
    sweep.log.info("top configurations:\n" + summary.head(15)[columns].to_string())
    fit_final(sweep, sc, bulk, folds, summary.iloc[0].to_dict())


if __name__ == "__main__":
    main()
