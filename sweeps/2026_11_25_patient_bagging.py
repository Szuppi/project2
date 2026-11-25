"""Bagging over training patients, tested in leave-one-patient-out cross-validation.

For every held-out patient P, the standard fit (all four other patients) is
averaged with the four fits that each leave out one more training patient
(`codebase/experiments/patient_bagging.py`): weight_full * standard +
(1 - weight_full) * mean of the subset fits, with weight_full 0 (subset fits
only), 0.2 (uniform over all five fits) and 0.5. Raw probabilities are
averaged; temperatures are refit as in the entry script.

    python sweeps/2026_11_25_patient_bagging.py cpu      logistic regression and specialists
    python sweeps/2026_11_25_patient_bagging.py scanvi   scANVI, seeds 0-2 (GPU)

cpu: the current best (15 scANVI seeds, w 0.8, both specialists) with the
logistic regression of the blend bagged, the two specialists bagged, or all
three, compared with the current best.

scanvi: scANVI seed s bagged, scored as a one-seed pipeline (blend with the
standard logistic regression at w 0.8, then the entry script's specialists)
and paired with the standard one-seed pipeline of the same seed.
"""

import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from run_submission import SubmissionConfig

from codebase.experiments.acceptance import acceptance
from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import blend_components_out_of_fold
from codebase.experiments.cross_validation import (
    OutOfFold,
    calibrate_out_of_fold,
    out_of_fold_predictions,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.patient_bagging import bagged, subset_predictions
from codebase.experiments.pipeline import blend, score_pipeline
from codebase.experiments.seed_screen import (
    Downstream,
    paired_gains,
    screen_scores,
    with_reference_p7_endothelial,
)
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.cytotoxic import NK_T, CytotoxicSpecialist
from codebase.models.annotation.logreg import LogRegAnnotator
from codebase.models.annotation.scanvi import ScanviAnnotator
from codebase.models.annotation.specialist import (
    GroupSpecialist,
    refine_with_specialist,
    specialist_cache_config,
)

CONFIG = SubmissionConfig()
WEIGHTS_FULL = [0.0, 0.2, 0.5]
SEEDS = [0, 1, 2]
SCANVI_WEIGHT = 0.8
CURRENT_BEST = "current_best"


class Member:
    """A model of the pipeline with its standard and subset out-of-fold raw probabilities."""

    def __init__(self, name, make_model, cache_config, seed, sc, folds, log):
        self.standard = out_of_fold_predictions(
            name, make_model, cache_config, sc, folds, seed, log
        )
        self.subsets = subset_predictions(name, make_model, cache_config, sc, seed, log)
        self.sc, self.folds = sc, folds

    def probs(self, weight_full: float | None) -> np.ndarray:
        if weight_full is None:
            return self.standard.probs
        return bagged(self.standard.probs, self.subsets, self.sc, self.folds, weight_full)

    def calibrated(self, weight_full: float | None) -> np.ndarray:
        oof = OutOfFold(self.probs(weight_full), self.standard.fold, self.standard.train_priors)
        return calibrate_out_of_fold(oof, self.sc, "none")[0]


def downstream(base, group, cytotoxic, gate, labels) -> np.ndarray:
    refined = refine_with_specialist(base, group, CONFIG.specialist.group, CONFIG.beta)
    refined = refine_with_specialist(refined, cytotoxic, NK_T, CONFIG.cytotoxic_beta, gate)
    return apply_temperature(refined, fit_temperature(refined, labels))


def blended(scanvi_cells, logreg_cells, labels) -> np.ndarray:
    pooled = blend([scanvi_cells, logreg_cells], [SCANVI_WEIGHT, 1 - SCANVI_WEIGHT])
    return apply_temperature(pooled, fit_temperature(pooled, labels))


def score(sweep, label, record, cells, sc, bulk, folds, reference=None) -> None:
    versions = {"": cells}
    if reference is not None:
        versions["_p7ref"] = with_reference_p7_endothelial(cells, reference, sc)
    for suffix, version in versions.items():
        if sweep.is_done(label + suffix):
            continue
        metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, version, CONFIG.bulk)
        metrics.update(screen_scores(fold_scores))
        sweep.record(label + suffix, record, metrics, fold_scores)
        sweep.log.info(
            f"{label + suffix}: S {metrics['S_pooled']:.5f} w/o P7 "
            f"{metrics['S_pooled_without_P7']:.5f} S_w {metrics['S_weighted']:.5f} folds "
            + " ".join(f"{s:.4f}" for s in fold_scores["S"])
        )


def members(sc, folds, log) -> dict[str, Member]:
    logreg = CONFIG.blend.logreg
    specialist = CONFIG.specialist
    cytotoxic = CONFIG.cytotoxic
    return {
        "logreg": Member(
            "logreg", partial(LogRegAnnotator, logreg), asdict(logreg), logreg.seed, sc, folds, log
        ),
        "group": Member(
            "specialist",
            partial(GroupSpecialist, specialist, stress_feature=CONFIG.stress_feature),
            specialist_cache_config(specialist, stress_feature=CONFIG.stress_feature),
            specialist.seed,
            sc,
            folds,
            log,
        ),
        "cytotoxic": Member(
            "cytotoxic",
            partial(CytotoxicSpecialist, cytotoxic),
            asdict(cytotoxic),
            cytotoxic.seed,
            sc,
            folds,
            log,
        ),
    }


def cpu(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    components, _ = blend_components_out_of_fold(CONFIG.blend, sc, folds, sweep.log.info)
    parts = members(sc, folds, sweep.log.info)
    gate = Downstream(CONFIG, sc, folds).gate

    def pipeline(bag_logreg, bag_specialists, weight):
        logreg_w = weight if bag_logreg else None
        spec_w = weight if bag_specialists else None
        base = blended(components["scanvi"], parts["logreg"].calibrated(logreg_w), labels)
        group, cyto = parts["group"].probs(spec_w), parts["cytotoxic"].probs(spec_w)
        return downstream(base, group, cyto, gate, labels)

    best = pipeline(False, False, None)
    score(sweep, CURRENT_BEST, {"bagged": "none"}, best, sc, bulk, folds)
    for name, flags in {
        "logreg": (True, False),
        "specialists": (False, True),
        "all_cpu": (True, True),
    }.items():
        for weight in WEIGHTS_FULL:
            cells = pipeline(*flags, weight)
            record = {"bagged": name, "weight_full": weight}
            score(sweep, f"bag_{name}_wf{weight:g}", record, cells, sc, bulk, folds, best)
    summary_against(sweep, CURRENT_BEST, "bag_")


def summary_against(sweep, reference_label, prefix) -> None:
    summary = sweep.summary(rank_by="S_pooled")
    reference = pd.read_csv(sweep.metrics_dir / f"{reference_label}_folds.csv", index_col=0)
    rows = []
    for label in summary["label"]:
        if not label.startswith(prefix) or label.endswith("_p7ref"):
            continue
        folds = pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)
        row = {"label": label, **screen_scores(folds), **acceptance(folds, reference)}
        p7ref = sweep.metrics_dir / f"{label}_p7ref_folds.csv"
        if p7ref.exists():
            row["S_p7ref"] = screen_scores(pd.read_csv(p7ref, index_col=0))["S_pooled"]
        row["folds"] = " ".join(f"{s:.4f}" for s in folds["S"])
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(sweep.output_dir / f"comparison_{prefix.strip('_')}.csv", index=False)
    pd.set_option("display.width", 250)
    sweep.log.info(f"against {reference_label}:\n" + table.to_string())


def scanvi(sweep, sc, bulk, folds) -> None:
    labels = sc.labels()
    components, _ = blend_components_out_of_fold(CONFIG.blend, sc, folds, sweep.log.info)
    logreg_cells = components["logreg"]
    down = Downstream(CONFIG, sc, folds)
    pairs = {f"scanvi_wf{w:g}": [] for w in WEIGHTS_FULL}
    for seed in SEEDS:
        config = replace(CONFIG.blend.scanvi, seed=seed)
        sweep.log.info(f"scANVI seed {seed}")
        member = Member(
            "scanvi",
            partial(ScanviAnnotator, config),
            asdict(config),
            seed,
            sc,
            folds,
            sweep.log.info,
        )
        standard = down(blended(member.calibrated(None), logreg_cells, labels))
        score(sweep, f"scanvi_standard_s{seed}", {"seed": seed}, standard, sc, bulk, folds)
        for weight in WEIGHTS_FULL:
            cells = down(blended(member.calibrated(weight), logreg_cells, labels))
            label = f"scanvi_wf{weight:g}_s{seed}"
            record = {"seed": seed, "weight_full": weight}
            score(sweep, label, record, cells, sc, bulk, folds, standard)
            pairs[f"scanvi_wf{weight:g}"].append((label, f"scanvi_standard_s{seed}"))
    for suffix in ["", "_p7ref"]:
        table = paired_gains(
            sweep.metrics_dir,
            {name: [(c + suffix, b) for c, b in p] for name, p in pairs.items()},
        )
        table.to_csv(sweep.output_dir / f"paired_scanvi{suffix}.csv", index=False)
        sweep.log.info(f"paired with the standard fit{suffix}:\n" + table.to_string())


def main() -> None:
    pin_threads()
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    {"cpu": cpu, "scanvi": scanvi}[sys.argv[1]](sweep, sc, bulk, folds)


if __name__ == "__main__":
    main()
