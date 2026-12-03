"""A fixed Myofibroblast share for pericyte-like cells, on the s1 cells.

Pericyte-like cells are selected without labels (mural.pericyte_gate): RGS5
above 1.5 log-CP10k and no LUM, CFD, PTPRC, PECAM1, VWF or CD3D counts. Their
probabilities are set to a share q for Myofibroblasts and 1 - q for
Fibroblasts, either within the cell's stromal mass (within_stromal) or in place
of the whole distribution (replace). Only 3 training cells pass the gate,
against about 300 test cells, so cross-validation measures the rule on very
few cells.

The bulk rows are fixed to the out-of-fold three-member bulk ensemble, so the
differences measure the cell change only.
"""

from pathlib import Path

from f1_submission import SubmissionConfig

from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.experiments.tnk_pipeline import (
    ENSEMBLE_BULK_OOF,
    read_bulk_table,
    reference_cells,
    scanvi_from_cache_only,
)
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.mural import MuralConfig, apply_mural_share, pericyte_gate

SHARE = 0.9
MODES = ("within_stromal", "replace")


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(8)
    scanvi_from_cache_only()
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    cells, _ = reference_cells(SubmissionConfig(), sc, folds, sweep.log.info)
    ensemble_bulk = read_bulk_table(ENSEMBLE_BULK_OOF)
    gate = pericyte_gate(sc)
    sweep.log.info(f"{gate.sum()} training cells pass the pericyte gate")

    candidates = {"s1": cells}
    for mode in MODES:
        config = MuralConfig(myofibroblast_share=SHARE, mode=mode)
        candidates[f"{mode}_q{SHARE}"] = apply_mural_share(cells, gate, config)
    for label, probs in candidates.items():
        fold_scores = score_folds(probs, ensemble_bulk, sc, bulk, folds)
        metrics = summarise_folds(fold_scores)
        mode = None if label == "s1" else label.rsplit("_q", 1)[0]
        sweep.record(label, {"mode": mode, "myofibroblast_share": SHARE}, metrics, fold_scores)
        sweep.log.info(f"{label}: S {metrics['S_pooled']!r}")
    sweep.summary()


if __name__ == "__main__":
    main()
