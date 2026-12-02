"""New models as an extra member of the scANVI + logreg pool.

Candidates: a logistic regression on binarised (detected / not detected)
HVGs and a small MLP on standardised log-CP10k HVGs (5 networks averaged).
Each is fit out of fold by patient, temperature-scaled on its pooled
out-of-fold predictions and added to the pool with weight h, while scANVI
and logreg keep their 0.8 / 0.2 ratio; the rest of the pipeline (blend
temperature, group specialist, cytotoxic specialist, final temperature) is
that of s2_dev_best (`sweeps/named_submissions.py`). The reference (h = 0) is that pipeline.

Before a candidate's weights are judged by the acceptance rule, its
headroom is logged: the best h on the same predictions (an optimistic upper
bound) and the correlation of its T vs NK and Myofibroblast vs T log-odds
with the current pipeline. A candidate whose bound gains less than 0.0003 is
not taken further.

Usage: python sweeps/2026_11_24_extra_members.py [candidate ...]
(default: all candidates).
"""

import json
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.acceptance import acceptance
from codebase.experiments.cross_validation import calibrate_out_of_fold, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.member_screen import (
    PipelineInputs,
    headroom,
    load_current_best,
    pipeline_cells,
    score_cells,
)
from codebase.experiments.metrics import confusion_table
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.detection_logreg import (
    DetectionLogRegAnnotator,
    DetectionLogRegConfig,
)
from codebase.models.annotation.mlp import MLPAnnotator, MLPConfig

CANDIDATES = {
    "detection_C0.01": (
        "detection_logreg",
        DetectionLogRegAnnotator,
        DetectionLogRegConfig(C=0.01),
    ),
    "detection_C0.1": ("detection_logreg", DetectionLogRegAnnotator, DetectionLogRegConfig(C=0.1)),
    "mlp_e30": ("mlp", MLPAnnotator, MLPConfig(n_epochs=30)),
    "mlp_e15": ("mlp", MLPAnnotator, MLPConfig(n_epochs=15)),
}
WEIGHTS = {"detection": [0.05, 0.1, 0.2], "mlp": [0.1, 0.2, 0.3]}
MIN_HEADROOM = 0.0003
REFERENCE = "reference"


def member_oof(name: str, sc, folds, log) -> np.ndarray:
    model_name, model, config = CANDIDATES[name]
    start = time.time()
    oof = out_of_fold_predictions(
        model_name, partial(model, config), asdict(config), sc, folds, config.seed, log
    )
    log(f"{name}: out-of-fold predictions in {time.time() - start:.0f} s")
    return calibrate_out_of_fold(oof, sc, "none")[0]


def record(sweep, label, config, cells, sc, bulk, folds) -> None:
    metrics, fold_scores, bulk_pred = score_cells(cells, sc, bulk, folds)
    sweep.record(label, config, metrics, fold_scores)
    run_dir = sweep.run_dir(label)
    np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
    bulk_pred.to_csv(run_dir / "oof_bulk.csv")
    confusion_table(cells, sc.labels()).to_csv(run_dir / "confusion.csv")
    sweep.log.info(
        f"{label}: S_pooled {metrics['S_pooled']:.5f} (cell {metrics['cell_term_pooled']:.5f}, "
        f"bulk {metrics['bulk_term_pooled']:.5f}), S_weighted {metrics['S_weighted']:.5f}, "
        f"folds {' '.join(f'{s:.5f}' for s in fold_scores['S'])}"
    )


def screen(sweep, name, member, inputs: PipelineInputs, sc, bulk, folds) -> bool:
    bound = headroom(member, inputs, sc, bulk, folds)
    (sweep.output_dir / f"headroom_{name}.json").write_text(json.dumps(bound, indent=2))
    sweep.log.info(f"{name} headroom: {json.dumps(bound)}")
    if bound["gain"] > -MIN_HEADROOM:
        sweep.log.info(f"{name}: upper bound {bound['gain']:+.5f} below {MIN_HEADROOM}, skipped")
        return False
    for weight in WEIGHTS[name.split("_")[0]]:
        label = f"{name}_h{weight:g}"
        if not sweep.is_done(label):
            cells = pipeline_cells(inputs, sc.labels(), member, weight)
            record(sweep, label, {"member": name, "weight": weight}, cells, sc, bulk, folds)
    return True


def compare(sweep) -> None:
    def folds_of(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    labels = [p.stem for p in sweep.metrics_dir.glob("*.json") if p.stem != REFERENCE]
    comparison = {label: acceptance(folds_of(label), folds_of(REFERENCE)) for label in labels}
    (sweep.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    if not comparison:
        return
    table = pd.DataFrame(comparison).T.sort_values("delta_S_pooled")
    sweep.log.info(f"acceptance against {REFERENCE}:\n{table.to_string()}")


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    inputs = load_current_best(sc, folds, sweep.log.info)
    if not sweep.is_done(REFERENCE):
        cells = pipeline_cells(inputs, sc.labels())
        record(sweep, REFERENCE, {"member": "none", "weight": 0.0}, cells, sc, bulk, folds)

    for name in sys.argv[1:] or CANDIDATES:
        member = member_oof(name, sc, folds, sweep.log.info)
        screen(sweep, name, member, inputs, sc, bulk, folds)
    compare(sweep)


if __name__ == "__main__":
    main()
