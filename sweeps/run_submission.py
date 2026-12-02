"""Reproduce the selected Kaggle submission from the competition data.

1. Base cell probabilities: 15 scANVI seeds averaged and blended 0.8 / 0.2 with
   a logistic regression on 2000 HVGs; a specialist for T cells, NK cells and
   Myofibroblasts refines the blend (beta 0.25). scANVI is fit once per test
   patient (s5; s6; s9 + s10), so that each fit has exactly one unlabelled
   patient, as in cross-validation.
2. Bulk deconvolution, from the base cell probabilities: the mean of weighted
   constrained least squares (W-CLS) with a median gene bias, W-CLS with a
   trimmed-mean gene bias, and neural networks trained on simulated bulks.
3. T/NK split of the cells: first replaced by the split of the same blend and
   specialist with a gene booster in place of the logistic regression, then
   mixed 50 / 50 with a T/NK expert averaged over left-out patients. The T + NK
   probability of each cell, the other types and the bulk rows stay as they are.
   The two steps start from the CSV file of the step before, as when the
   selected file was made, so that the output is identical to it.

Every temperature is fit on leave-one-patient-out predictions of the training
cells. The README explains how the settings were chosen.

Output: logs/sweep_outputs/run_submission/submission.csv, with the files of
the first two steps next to it.
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import (
    BlendConfig,
    blend_components_out_of_fold,
    blend_out_of_fold,
    blend_test,
    scanvi_test,
)
from codebase.experiments.cross_validation import fit_and_predict, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import BulkModelConfig, blend, deconvolve_test
from codebase.experiments.submission import write_submission
from codebase.experiments.sweep import Sweep
from codebase.features.io import CELL_TYPES, BulkData, SingleCellData, load_bulk, load_single_cell
from codebase.models.annotation.gene_booster import GeneBooster, GeneBoosterConfig
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)
from codebase.models.annotation.tnk_expert import (
    NK_CELLS,
    TNK,
    TnkExpert,
    TnkExpertConfig,
    fit_tnk_temperature,
    replace_tnk_split,
)
from codebase.models.deconvolution.learner import LearnerConfig

# The lbfgs fits of the logistic regressions depend on the BLAS thread count: with 8
# instead of 20 threads the test probabilities differ. The submission
# was made with 20, the core count of the machine in the README.
BLAS_THREADS = 20


@dataclass
class SubmissionConfig:
    blend: BlendConfig = field(
        default_factory=lambda: BlendConfig(n_scanvi_seeds=15, scanvi_weight=0.8)
    )
    specialist: SpecialistConfig = field(
        default_factory=lambda: SpecialistConfig(
            group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False
        )
    )
    beta: float = 0.25
    bulk: BulkModelConfig = field(
        default_factory=lambda: BulkModelConfig(
            trimmed_bias_member=0.3, learner=LearnerConfig(replicates=3)
        )
    )
    booster: GeneBoosterConfig = field(default_factory=GeneBoosterConfig)
    # Not 1 - 0.8, which differs from 0.2 in the last bit and gave other temperatures.
    booster_weight: float = 0.2
    tnk_expert: TnkExpertConfig = field(default_factory=TnkExpertConfig)
    tnk_expert_weight: float = 0.5


@dataclass
class TestPredictions:
    cells: np.ndarray  # base model, before the T/NK steps
    bulk: pd.DataFrame
    booster_split: np.ndarray  # columns T, NK
    expert_split: np.ndarray
    temperatures: dict


def booster_blend(
    config: SubmissionConfig,
    sc: SingleCellData,
    test_sc: SingleCellData,
    specialist_oof: np.ndarray,
    specialist_test: np.ndarray,
    temperatures: dict,
    log: Callable[[str], None],
) -> np.ndarray:
    """Test probabilities of the base model with the gene booster as the second blend member.

    Adds the temperatures of the booster, its blend and the refined blend to `temperatures`.
    """
    folds, labels = leave_one_patient_out(sc), sc.labels()
    booster = partial(GeneBooster, config.booster)
    weights = [config.blend.scanvi_weight, config.booster_weight]
    group = config.specialist.group

    components, _ = blend_components_out_of_fold(config.blend, sc, folds, log)
    raw_oof = out_of_fold_predictions(
        "gene_booster", booster, asdict(config.booster), sc, folds, config.booster.seed, log
    ).probs
    temperatures["booster"] = fit_temperature(raw_oof, labels)
    booster_oof = apply_temperature(raw_oof, temperatures["booster"])
    blend_oof = blend([components["scanvi"], booster_oof], weights)
    temperatures["booster_blend"] = fit_temperature(blend_oof, labels)
    refined_oof = refine_with_specialist(
        apply_temperature(blend_oof, temperatures["booster_blend"]),
        specialist_oof,
        group,
        config.beta,
    )
    temperatures["booster_specialist"] = fit_temperature(refined_oof, labels)

    _, raw_test = fit_and_predict(booster, sc, test_sc, config.booster.seed)
    scanvi = scanvi_test(config.blend, sc, test_sc, temperatures["scanvi"], per_patient=True)
    blend_probs = blend([scanvi, apply_temperature(raw_test, temperatures["booster"])], weights)
    refined = refine_with_specialist(
        apply_temperature(blend_probs, temperatures["booster_blend"]),
        specialist_test,
        group,
        config.beta,
    )
    return apply_temperature(refined, temperatures["booster_specialist"])


def tnk_expert_split(
    config: SubmissionConfig, sc: SingleCellData, test_sc: SingleCellData, temperatures: dict
) -> np.ndarray:
    """Calibrated T/NK split (columns T, NK) of the test cells from the averaged expert.

    The temperature is fit on the true T and NK cells and added to `temperatures`.
    """
    expert = partial(TnkExpert, config.tnk_expert)
    seed, labels = config.tnk_expert.seed, sc.labels()
    oof = out_of_fold_predictions(
        "tnk_expert",
        expert,
        asdict(config.tnk_expert),
        sc,
        leave_one_patient_out(sc),
        seed,
        log=lambda _: None,  # the accuracy over all nine types says nothing about this model
    ).probs
    is_tnk = np.isin(labels, TNK)
    temperatures["tnk_expert"] = fit_tnk_temperature(
        oof[is_tnk][:, TNK], labels[is_tnk] == NK_CELLS
    )
    _, raw = fit_and_predict(expert, sc, test_sc, seed)
    return apply_temperature(raw[:, TNK], temperatures["tnk_expert"])


def predict_test(
    config: SubmissionConfig,
    sc: SingleCellData,
    bulk: BulkData,
    test_sc: SingleCellData,
    test_bulk: BulkData,
    log: Callable[[str], None] = print,
) -> TestPredictions:
    """Base cell probabilities, bulk proportions and the two T/NK splits of the test data."""
    folds = leave_one_patient_out(sc)
    specialist = partial(GroupSpecialist, config.specialist)

    log("out-of-fold blend and temperatures")
    base_oof, temperatures = blend_out_of_fold(config.blend, sc, folds, log)
    specialist_oof = out_of_fold_predictions(
        "specialist", specialist, asdict(config.specialist), sc, folds, config.specialist.seed
    ).probs
    refined_oof = refine_with_specialist(
        base_oof, specialist_oof, config.specialist.group, config.beta
    )
    temperatures["specialist"] = fit_temperature(refined_oof, sc.labels())

    log("final fit on all training cells, scANVI once per test patient")
    _, specialist_test = fit_and_predict(specialist, sc, test_sc, config.specialist.seed)
    base_test = blend_test(config.blend, sc, test_sc, temperatures, per_patient=True)
    refined = refine_with_specialist(
        base_test, specialist_test, config.specialist.group, config.beta
    )
    cells = apply_temperature(refined, temperatures["specialist"])

    log("bulk deconvolution")
    bulk_pred = deconvolve_test(sc, bulk, test_sc, cells, test_bulk, config.bulk)

    log("gene booster and T/NK expert")
    booster_cells = booster_blend(
        config, sc, test_sc, specialist_oof, specialist_test, temperatures, log
    )
    booster_split = booster_cells[:, TNK] / booster_cells[:, TNK].sum(axis=1, keepdims=True)
    expert_split = tnk_expert_split(config, sc, test_sc, temperatures)
    return TestPredictions(cells, bulk_pred, booster_split, expert_split, temperatures)


def read_cells(path: Path, ids) -> np.ndarray:
    """Cell rows of a submission file, read with pandas' default parser and renormalised.

    The default parser can differ from the written value in the last bit. The
    selected file was made with it, so it is kept.
    """
    cells = pd.read_csv(path).set_index("id").loc[ids, CELL_TYPES].to_numpy()
    return cells / cells.sum(axis=1, keepdims=True)


def read_exact(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="id", float_precision="round_trip")


def write_outputs(
    run_dir: Path,
    config: SubmissionConfig,
    test_sc: SingleCellData,
    test_bulk: BulkData,
    predictions: TestPredictions,
) -> Path:
    """Write the base file, then apply each T/NK step to the file before it.

    The bulk rows of the base file are read back from their own file. The booster
    step keeps the written T + NK value of every cell; the expert step mixes its
    split into the renormalised cells of the booster file.
    """
    details = {"config": asdict(config), "temperatures": predictions.temperatures}
    (run_dir / "final_fit.json").write_text(json.dumps(details, indent=2, default=str))
    ids = test_sc.adata.obs_names
    bulk_path = run_dir / "test_bulk.csv"
    predictions.bulk.to_csv(bulk_path)
    bulk = pd.read_csv(bulk_path, index_col=0).loc[test_bulk.metadata.index, CELL_TYPES]
    base_path = run_dir / "base_submission.csv"
    write_submission(
        ids.tolist(),
        predictions.cells,
        test_bulk.metadata.index.tolist(),
        bulk.to_numpy(),
        base_path,
    )

    booster_path = run_dir / "booster_submission.csv"
    table = read_exact(base_path)
    split = replace_tnk_split(read_cells(base_path, ids), predictions.booster_split)[:, TNK]
    split /= split.sum(axis=1, keepdims=True)
    table.loc[ids, CELL_TYPES] = replace_tnk_split(table.loc[ids, CELL_TYPES].to_numpy(), split)
    table.to_csv(booster_path)

    path = run_dir / "submission.csv"
    table = read_exact(booster_path)
    table.loc[ids, CELL_TYPES] = replace_tnk_split(
        read_cells(booster_path, ids), predictions.expert_split, config.tnk_expert_weight
    )
    table.to_csv(path)
    return path


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA GPU is needed: the bulk networks give different results on a CPU")
    sweep = Sweep(Path(__file__).stem)
    config = SubmissionConfig()
    sc, bulk = load_single_cell("train"), load_bulk("train")
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    with threadpool_limits(limits=BLAS_THREADS):
        predictions = predict_test(config, sc, bulk, test_sc, test_bulk, sweep.log.info)
    path = write_outputs(sweep.output_dir, config, test_sc, test_bulk, predictions)
    sweep.log.info(f"submission written to {path}")


if __name__ == "__main__":
    main()
