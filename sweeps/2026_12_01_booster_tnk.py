"""The gene booster in place of the logistic regression: in the whole blend, or for T/NK only.

The cached gene booster of 2026_12_01_gene_boosting (2000 HVGs, temperature-
scaled) takes a share h of the logistic regression's weight in the s1 blend:
scANVI, logistic regression and booster are pooled with weights 0.8,
0.2 (1 - h) and 0.2 h, then refined by the group specialist and
temperature-scaled as in s1.

(a) blend_share<h>: the cells of share h, scored end to end with the W-CLS
    bulk model of s1 (h = 0 is s1). blend_share_nested takes for each held-out
    patient the share with the lowest pooled S of the other four folds.
(b) tnk_split_share<h>: the s1 cells with only the T/NK split taken from the
    cells of share h; every cell keeps its T + NK probability and its other
    types. The bulk rows are fixed to the out-of-fold three-member bulk
    ensemble, so tnk_split_share0.0 is the ensemble with the s1 cells and the
    differences measure the cell change only.

Output in logs/sweep_outputs/2026_12_01_booster_tnk/:
    base_cells.npz          s1 cells (probs, obs_names)
    booster_split_cells.npz s1 cells with the T/NK split of share 1 (probs, obs_names)
"""

from pathlib import Path

import numpy as np
from f1_submission import SubmissionConfig

from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.experiments.tnk_pipeline import (
    ENSEMBLE_BULK_OOF,
    booster_blend_cells,
    choose_by_other_folds,
    read_bulk_table,
    scanvi_from_cache_only,
    tnk_split,
)
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.tnk_expert import replace_tnk_split

SHARES = (0.0, 0.5, 1.0)


def main() -> None:
    pin_threads()
    scanvi_from_cache_only()
    sweep = Sweep(Path(__file__).stem)
    config = SubmissionConfig()
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    cells = booster_blend_cells(config, sc, folds, SHARES, sweep.log.info)

    def record(label: str, settings: dict, fold_scores) -> None:
        metrics = summarise_folds(fold_scores)
        sweep.record(label, settings, metrics, fold_scores)
        sweep.log.info(f"{label}: S {metrics['S_pooled']!r}")

    tables = {
        share: score_pipeline(sc, bulk, folds, cells[share], config.bulk)[1] for share in SHARES
    }
    for share in SHARES:
        record(
            f"blend_share{share}", {"part": "blend", "share": share, "bulk": "wcls"}, tables[share]
        )
    chosen, nested = choose_by_other_folds(cells, tables, sc, folds)
    record(
        "blend_share_nested",
        {"part": "blend", "share": str(chosen), "bulk": "wcls"},
        score_pipeline(sc, bulk, folds, nested, config.bulk)[1],
    )

    base = cells[0.0]
    ensemble_bulk = read_bulk_table(ENSEMBLE_BULK_OOF)
    settings = {"part": "tnk_split", "bulk": "ensemble"}
    record(
        "tnk_split_share0.0",
        settings | {"share": 0.0},
        score_folds(base, ensemble_bulk, sc, bulk, folds),
    )
    splits = {share: replace_tnk_split(base, tnk_split(cells[share])) for share in SHARES[1:]}
    for share, probs in splits.items():
        record(
            f"tnk_split_share{share}",
            settings | {"share": share},
            score_folds(probs, ensemble_bulk, sc, bulk, folds),
        )
    obs_names = np.asarray(sc.adata.obs_names, dtype=str)
    np.savez_compressed(sweep.output_dir / "base_cells.npz", probs=base, obs_names=obs_names)
    np.savez_compressed(
        sweep.output_dir / "booster_split_cells.npz", probs=splits[1.0], obs_names=obs_names
    )
    sweep.summary()


if __name__ == "__main__":
    main()
