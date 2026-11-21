"""Final fit of the 15-seed pipeline with two scANVI test protocols, one submission each.

The configuration (scANVI weight, specialist beta) is the best 15-seed entry of
2026_11_21_scanvi_15_seeds. scANVI is fit on all training cells with either

- pooled: all four test samples as one unlabelled pool (the protocol so far);
- per_patient: one fit per test patient (P5, P6, P8), so that each fit has
  exactly one unlabelled patient, as in cross-validation.

Logistic regression, the specialist and the bulk model are shared. The two
submissions differ only in the scANVI test probabilities, so their Kaggle
scores show how much the protocol matters; `protocol_comparison.json`
records how far their predictions differ.
"""

import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import BlendConfig, blend_out_of_fold, blend_test
from codebase.experiments.cross_validation import fit_and_predict, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import BulkModelConfig, deconvolve_test
from codebase.experiments.submission import write_submission
from codebase.experiments.sweep import Sweep
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)
from codebase.paths import METRICS_DIR

SEED_SWEEP = "2026_11_21_scanvi_15_seeds"
N_SEEDS = 15
SPECIALIST = SpecialistConfig(group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False)
PROTOCOLS = {"pooled": False, "per_patient": True}


def best_configuration() -> dict:
    summary = pd.read_csv(METRICS_DIR / SEED_SWEEP / "summary.csv")
    best = summary[summary["n_scanvi_seeds"] == N_SEEDS].sort_values("S_pooled").iloc[0]
    return {
        "label": best["label"],
        "scanvi_weight": float(best["scanvi_weight"]),
        "beta": float(best["beta"]),
        "S_pooled": float(best["S_pooled"]),
    }


def compare_protocols(test_sc, cells: dict, bulk: dict) -> dict:
    pooled, per_patient = cells["pooled"], cells["per_patient"]
    comparison = {"per_sample": {}}
    for sample in sorted(set(test_sc.samples), key=lambda s: int(s[1:])):
        mask = test_sc.samples == sample
        comparison["per_sample"][sample] = {
            "argmax_agreement": float(
                (pooled[mask].argmax(1) == per_patient[mask].argmax(1)).mean()
            ),
            "mean_abs_prob_difference": float(np.abs(pooled[mask] - per_patient[mask]).mean()),
            "composition_pooled": dict(zip(CELL_TYPES, pooled[mask].mean(0).round(4).tolist())),
            "composition_per_patient": dict(
                zip(CELL_TYPES, per_patient[mask].mean(0).round(4).tolist())
            ),
        }
    difference = bulk["pooled"] - bulk["per_patient"]
    comparison["bulk_mean_squared_difference"] = float((difference**2).sum(axis=1).mean())
    return comparison


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    folds = leave_one_patient_out(sc)
    labels = sc.labels()
    best = best_configuration()
    sweep.log.info(f"configuration: {best}")
    config = BlendConfig(n_scanvi_seeds=N_SEEDS, scanvi_weight=best["scanvi_weight"])

    base_oof, temperatures = blend_out_of_fold(config, sc, folds, sweep.log.info)
    specialist_oof = out_of_fold_predictions(
        "specialist", partial(GroupSpecialist, SPECIALIST), asdict(SPECIALIST), sc, folds, 0
    ).probs
    refined_oof = refine_with_specialist(base_oof, specialist_oof, SPECIALIST.group, best["beta"])
    specialist_temperature = fit_temperature(refined_oof, labels)
    _, specialist_test = fit_and_predict(partial(GroupSpecialist, SPECIALIST), sc, test_sc, 0)
    bulk_config = BulkModelConfig()

    cells, bulk_preds = {}, {}
    for protocol, per_patient in PROTOCOLS.items():
        sweep.log.info(f"final fit, scANVI protocol {protocol}")
        base_test = blend_test(config, sc, test_sc, temperatures, per_patient=per_patient)
        refined = refine_with_specialist(base_test, specialist_test, SPECIALIST.group, best["beta"])
        cells[protocol] = apply_temperature(refined, specialist_temperature)
        bulk_preds[protocol] = deconvolve_test(
            sc, bulk, test_sc, cells[protocol], test_bulk, bulk_config
        )

        run_dir = sweep.run_dir(f"{best['label']}_{protocol}")
        final_fit = {
            "configuration": best,
            "scanvi_protocol": protocol,
            "blend": asdict(config),
            "blend_temperatures": temperatures,
            "specialist": {**asdict(SPECIALIST), "beta": best["beta"]},
            "specialist_temperature": specialist_temperature,
            "bulk": asdict(bulk_config),
        }
        (run_dir / "final_fit.json").write_text(json.dumps(final_fit, indent=2, default=str))
        np.savez_compressed(run_dir / "test_cells.npz", probs=cells[protocol])
        write_submission(
            test_sc.adata.obs_names.tolist(),
            cells[protocol],
            test_bulk.metadata.index.tolist(),
            bulk_preds[protocol].to_numpy(),
            run_dir / "submission.csv",
        )
        sweep.log.info(f"submission written to {run_dir / 'submission.csv'}")

    comparison = compare_protocols(test_sc, cells, bulk_preds)
    (sweep.output_dir / "protocol_comparison.json").write_text(json.dumps(comparison, indent=2))
    sweep.log.info("protocol comparison:\n" + json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
