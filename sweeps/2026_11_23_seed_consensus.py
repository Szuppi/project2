"""A label-free check of scANVI seeds: agreement of each seed with the consensus of the others.

On P7 three of the 15 seeds turn most held-out endothelial cells into
Myofibroblasts (2026_11_23_p7_seed_modes). Such a seed disagrees with the
other seeds on a whole population, which can be seen without labels. For
every fold and seed we compute the share of held-out cells whose argmax
matches the argmax of the mean of the other 14 seeds, and its robust z-score
(median and MAD over the 15 seeds of that fold). Entropy, mean maximum
probability and the distance of the predicted composition to the consensus
composition are recorded as alternatives.

Seeds with z below a threshold are then left out of the average, per fold
(the same rule can be applied per test patient), and the cell pipeline of
2026_11_21_scanvi_15_seeds (w 0.8, beta 0.25) is rescored. The per-cell
median over seeds is scored as a threshold-free alternative, and dropping
the three known bad seeds on P7 only as a label-informed reference.
"""

import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.acceptance import acceptance
from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import BlendConfig, _scanvi_test_predictions
from codebase.experiments.cross_validation import (
    OutOfFold,
    calibrate_out_of_fold,
    out_of_fold_predictions,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import blend, score_pipeline
from codebase.experiments.sweep import Sweep
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator
from codebase.models.annotation.scanvi import ScanviAnnotator
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
)

N_SEEDS = 15
BLEND = BlendConfig(n_scanvi_seeds=N_SEEDS, scanvi_weight=0.8)
BETA = 0.25
SPECIALIST = SpecialistConfig(group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False)
Z_THRESHOLDS = [3.0, 4.0, 5.0]
KNOWN_BAD_P7 = [6, 9, 12]
BASELINE = "mean_all"


def robust_z(values: np.ndarray) -> np.ndarray:
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    return (values - median) / mad


def consensus_agreement(probs: np.ndarray) -> np.ndarray:
    """Per seed, the share of cells whose argmax matches the mean of the other seeds."""
    total = probs.sum(axis=0)
    n = len(probs)
    return np.array(
        [
            (probs[s].argmax(axis=1) == ((total - probs[s]) / (n - 1)).argmax(axis=1)).mean()
            for s in range(n)
        ]
    )


def seed_signals(probs: np.ndarray, labels: np.ndarray, folds: np.ndarray) -> pd.DataFrame:
    rows = []
    for fold in np.unique(folds):
        mask = folds == fold
        fold_probs, fold_labels = probs[:, mask], labels[mask]
        agreement = consensus_agreement(fold_probs)
        for seed, (p, a, z) in enumerate(zip(fold_probs, agreement, robust_z(agreement))):
            others = (fold_probs.sum(axis=0) - p) / (len(fold_probs) - 1)
            rows.append(
                {
                    "fold": fold,
                    "seed": seed,
                    "accuracy": (p.argmax(axis=1) == fold_labels).mean(),
                    "agreement": a,
                    "agreement_z": z,
                    "entropy": -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1).mean(),
                    "mean_max_prob": p.max(axis=1).mean(),
                    "composition_l1": np.abs(p.mean(axis=0) - others.mean(axis=0)).sum(),
                }
            )
    return pd.DataFrame(rows)


def kept_seeds(signals: pd.DataFrame, threshold: float) -> dict[str, list[int]]:
    return {
        fold: group.loc[group["agreement_z"] >= -threshold, "seed"].tolist()
        for fold, group in signals.groupby("fold")
    }


def combine(probs: np.ndarray, folds: np.ndarray, kept: dict[str, list[int]]) -> np.ndarray:
    combined = np.empty(probs.shape[1:])
    for fold, seeds in kept.items():
        mask = folds == fold
        combined[mask] = probs[seeds][:, mask].mean(axis=0)
    return combined


def median_over_seeds(probs: np.ndarray) -> np.ndarray:
    median = np.median(probs, axis=0)
    return median / median.sum(axis=1, keepdims=True)


def score(sweep, label, scanvi_raw, oof, logreg_cells, specialist, sc, bulk, folds, config):
    if sweep.is_done(label):
        return
    labels = sc.labels()
    scanvi_cells, _ = calibrate_out_of_fold(
        OutOfFold(scanvi_raw, oof.fold, oof.train_priors), sc, "none"
    )
    pooled = blend([scanvi_cells, logreg_cells], [BLEND.scanvi_weight, 1 - BLEND.scanvi_weight])
    base = apply_temperature(pooled, fit_temperature(pooled, labels))
    refined = refine_with_specialist(base, specialist, SPECIALIST.group, BETA)
    temperature = fit_temperature(refined, labels)
    cells = apply_temperature(refined, temperature)
    metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, cells)
    metrics["temperature"] = temperature
    sweep.record(label, config, metrics, fold_scores)
    sweep.log.info(
        f"{label}: S_pooled {metrics['S_pooled']:.5f} "
        f"(cell {metrics['cell_term_pooled']:.5f}, bulk {metrics['bulk_term_pooled']:.5f})"
    )


def test_set_flags(sweep, sc) -> None:
    """The same rule on the cached per-patient scANVI test predictions."""
    test_sc = load_single_cell("test")
    probs = np.stack(
        [
            _scanvi_test_predictions(replace(BLEND.scanvi, seed=seed), sc, test_sc, True)
            for seed in range(N_SEEDS)
        ]
    )
    signals = seed_signals(probs, np.zeros(test_sc.adata.n_obs, dtype=int), test_sc.patients)
    signals = signals.drop(columns="accuracy")
    signals.to_csv(sweep.output_dir / "test_signals.csv", index=False)
    flagged = {
        str(t): {f: sorted(set(range(N_SEEDS)) - set(s)) for f, s in kept_seeds(signals, t).items()}
        for t in Z_THRESHOLDS
    }
    (sweep.output_dir / "test_flagged_seeds.json").write_text(json.dumps(flagged, indent=2))
    sweep.log.info("seeds flagged per test patient:\n" + json.dumps(flagged, indent=2))


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    labels = sc.labels()

    seed_oofs = [
        out_of_fold_predictions(
            "scanvi", partial(ScanviAnnotator, c), asdict(c), sc, folds, c.seed, sweep.log.info
        )
        for c in (replace(BLEND.scanvi, seed=seed) for seed in range(N_SEEDS))
    ]
    oof = seed_oofs[0]
    probs = np.stack([o.probs for o in seed_oofs])
    logreg_cells, _ = calibrate_out_of_fold(
        out_of_fold_predictions(
            "logreg",
            partial(LogRegAnnotator, BLEND.logreg),
            asdict(BLEND.logreg),
            sc,
            folds,
            BLEND.logreg.seed,
            sweep.log.info,
        ),
        sc,
        "none",
    )
    specialist = out_of_fold_predictions(
        "specialist", partial(GroupSpecialist, SPECIALIST), asdict(SPECIALIST), sc, folds, 0
    ).probs

    signals = seed_signals(probs, labels, oof.fold)
    signals.to_csv(sweep.output_dir / "signals.csv", index=False)
    sweep.log.info("per-seed signals:\n" + signals.round(4).to_string())

    all_seeds = {fold.name: list(range(N_SEEDS)) for fold in folds}
    candidates = {BASELINE: all_seeds}
    for threshold in Z_THRESHOLDS:
        candidates[f"drop_z{threshold:g}"] = kept_seeds(signals, threshold)
    candidates["drop_known_bad_p7"] = {
        **all_seeds,
        "P7": [s for s in range(N_SEEDS) if s not in KNOWN_BAD_P7],
    }
    common = (oof, logreg_cells, specialist, sc, bulk, folds)
    for label, kept in candidates.items():
        dropped = {f: sorted(set(range(N_SEEDS)) - set(s)) for f, s in kept.items()}
        sweep.log.info(f"{label}: dropped seeds {dropped}")
        score(sweep, label, combine(probs, oof.fold, kept), *common, {"dropped": dropped})
    score(sweep, "median_all", median_over_seeds(probs), *common, {"aggregate": "median"})

    summary = sweep.summary(rank_by="S_pooled")
    columns = ["label", "S_pooled", "cell_term_pooled", "bulk_term_pooled"]
    sweep.log.info("configurations:\n" + summary[columns].to_string())

    def folds_of(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    comparison = {
        label: acceptance(folds_of(label), folds_of(BASELINE))
        for label in summary["label"]
        if label != BASELINE
    }
    (sweep.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    sweep.log.info(f"acceptance against {BASELINE}:\n" + json.dumps(comparison, indent=2))
    test_set_flags(sweep, sc)


if __name__ == "__main__":
    main()
