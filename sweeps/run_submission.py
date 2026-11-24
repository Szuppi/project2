"""Predict the test set with the current best pipeline.

The Kaggle submission (public score 0.05274) used steps 1-3 below with the
group specialist at C 0.1, without its stress feature and without the
cytotoxic specialist; `submission_package/` on the main branch reproduces it.

Pipeline (all choices come from the sweeps in this folder, see the README):

1. Cell annotation: 15 scANVI seeds averaged and blended 0.8 / 0.2 with a
   logistic regression on 2000 HVGs; a specialist for T cells, NK cells and
   Myofibroblasts (C 0.01, with the within-sample z-scored stress score as a
   feature) refines the blend (beta 0.25); a second specialist for NK vs T
   cells among CD3+ cytotoxic cells (soft gate, C 0.1) then redistributes
   their T + NK mass (beta 0.25 times the gate weight). Every temperature is
   fit on leave-one-patient-out predictions of the training cells.
2. scANVI on the test set is fit once per test patient (s5; s6; s9 + s10), so
   that each fit has exactly one unlabelled patient, as in cross-validation.
3. Bulk deconvolution: weighted constrained least squares against a
   signature built from the bulk's own single-cell sample, weighted by the
   predicted cell probabilities, with a per-gene sc-to-bulk bias learned
   on the training bulks.

Output: logs/sweep_outputs/run_submission/submission.csv
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import BlendConfig, blend_out_of_fold, blend_test
from codebase.experiments.cross_validation import fit_and_predict, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import BulkModelConfig, deconvolve_test, score_pipeline
from codebase.experiments.submission import write_submission
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import BulkData, SingleCellData, load_bulk, load_single_cell
from codebase.models.annotation.cytotoxic import (
    NK_T,
    CytotoxicConfig,
    CytotoxicSpecialist,
    gate_weights,
)
from codebase.models.annotation.mural import MuralConfig, apply_mural_share, pericyte_gate
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
    specialist_cache_config,
)


@dataclass
class SubmissionConfig:
    blend: BlendConfig = field(
        default_factory=lambda: BlendConfig(n_scanvi_seeds=15, scanvi_weight=0.8)
    )
    specialist: SpecialistConfig = field(
        default_factory=lambda: SpecialistConfig(
            group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False, C=0.01
        )
    )
    beta: float = 0.25
    stress_feature: bool = True
    cytotoxic: CytotoxicConfig | None = field(
        default_factory=lambda: CytotoxicConfig(
            gate="soft", n_genes_per_type=50, use_modules=False, C=0.1
        )
    )
    cytotoxic_beta: float = 0.25
    # Fixed Myofibroblast share for pericyte-like cells, applied after the final
    # temperature (off by default; not validatable by cross-validation).
    mural: MuralConfig | None = None
    bulk: BulkModelConfig = field(default_factory=BulkModelConfig)


def predict_test(
    config: SubmissionConfig,
    sc: SingleCellData,
    bulk: BulkData,
    test_sc: SingleCellData,
    test_bulk: BulkData,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Test cell probabilities, test bulk proportions and the fitted temperatures."""
    folds = leave_one_patient_out(sc)
    specialist = partial(GroupSpecialist, config.specialist, stress_feature=config.stress_feature)
    specialist_cache = specialist_cache_config(
        config.specialist, stress_feature=config.stress_feature
    )

    def refine(base, specialist_probs, cytotoxic_probs, data) -> np.ndarray:
        refined = refine_with_specialist(
            base, specialist_probs, config.specialist.group, config.beta
        )
        if config.cytotoxic is None:
            return refined
        weights = gate_weights(data, config.cytotoxic.gate)
        return refine_with_specialist(
            refined, cytotoxic_probs, NK_T, config.cytotoxic_beta, weights
        )

    log("out-of-fold blend, specialists and temperatures")
    base_oof, temperatures = blend_out_of_fold(config.blend, sc, folds, log)
    specialist_oof = out_of_fold_predictions(
        "specialist", specialist, specialist_cache, sc, folds, config.specialist.seed
    ).probs
    cytotoxic_oof = None
    if config.cytotoxic is not None:
        cytotoxic = partial(CytotoxicSpecialist, config.cytotoxic)
        cytotoxic_oof = out_of_fold_predictions(
            "cytotoxic", cytotoxic, asdict(config.cytotoxic), sc, folds, config.cytotoxic.seed
        ).probs
    refined_oof = refine(base_oof, specialist_oof, cytotoxic_oof, sc)
    temperatures["specialist"] = fit_temperature(refined_oof, sc.labels())
    cells_oof = apply_temperature(refined_oof, temperatures["specialist"])
    if config.mural is not None:
        gate = pericyte_gate(sc, config.mural.rgs5_min)
        cells_oof = apply_mural_share(cells_oof, gate, config.mural)
    metrics, _, _ = score_pipeline(sc, bulk, folds, cells_oof, config.bulk)
    log(
        f"out-of-fold S_pooled {metrics['S_pooled']:.5f} (cell {metrics['cell_term_pooled']:.5f}, "
        f"bulk {metrics['bulk_term_pooled']:.5f})"
    )

    log("final fit on all training cells, scANVI once per test patient")
    _, specialist_test = fit_and_predict(specialist, sc, test_sc, config.specialist.seed)
    cytotoxic_test = None
    if config.cytotoxic is not None:
        _, cytotoxic_test = fit_and_predict(cytotoxic, sc, test_sc, config.cytotoxic.seed)
    base_test = blend_test(config.blend, sc, test_sc, temperatures, per_patient=True)
    refined = refine(base_test, specialist_test, cytotoxic_test, test_sc)
    cells = apply_temperature(refined, temperatures["specialist"])
    if config.mural is not None:
        gate = pericyte_gate(test_sc, config.mural.rgs5_min)
        log(f"mural share {config.mural.myofibroblast_share} on {gate.sum()} pericyte-like cells")
        cells = apply_mural_share(cells, gate, config.mural)

    log("bulk deconvolution")
    bulk_pred = deconvolve_test(sc, bulk, test_sc, cells, test_bulk, config.bulk)
    return cells, bulk_pred, temperatures


def write_outputs(
    run_dir: Path, config: SubmissionConfig, test_sc, test_bulk, cells, bulk_pred, temperatures
) -> Path:
    details = {"config": asdict(config), "temperatures": temperatures}
    (run_dir / "final_fit.json").write_text(json.dumps(details, indent=2, default=str))
    path = run_dir / "submission.csv"
    write_submission(
        test_sc.adata.obs_names.tolist(),
        cells,
        test_bulk.metadata.index.tolist(),
        bulk_pred.to_numpy(),
        path,
    )
    return path


def main() -> None:
    pin_threads()
    sweep = Sweep(Path(__file__).stem)
    config = SubmissionConfig()
    sc, bulk = load_single_cell("train"), load_bulk("train")
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    cells, bulk_pred, temperatures = predict_test(
        config, sc, bulk, test_sc, test_bulk, sweep.log.info
    )
    path = write_outputs(
        sweep.output_dir, config, test_sc, test_bulk, cells, bulk_pred, temperatures
    )
    sweep.log.info(f"submission written to {path}")


if __name__ == "__main__":
    main()
