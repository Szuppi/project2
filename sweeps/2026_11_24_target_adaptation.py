"""Per-patient adaptation of the logistic-regression member with the pipeline's own predictions.

scANVI adapts to the unlabelled target patient, while the logistic regression
(weight 0.2 of the pool) does not. `AdaptedLogReg` refits it once per target
patient, using the final probabilities of the current best pipeline for the
target cells:

- soft pseudo-labels (threshold tau on max p, total target weight lambda);
- removal of the composition-unexplained mean expression shift (gamma);
- both together;
- the composition shift removed in the two specialists as well
  ("shift_specialists": specialists only; "shift_all": specialists and logreg).

In cross-validation the target probabilities are the pipeline's
out-of-fold predictions of the held-out patient; on the test set they are the
pipeline's test predictions, and each test patient gets its own refit. The
adapted regression replaces the logreg member (with its own out-of-fold
temperature), and the rest of the pipeline is rerun unchanged.

Besides the acceptance rule against the current best, every configuration
logs the change of the T/NK and Myofibroblast/T confusions, the score
without P7, and two label-free test diagnostics on s5 (NK share among
predicted T/NK cells, scANVI vs logreg argmax disagreement).

Usage: python sweeps/2026_11_24_target_adaptation.py [label prefix ...]
Run with OMP_NUM_THREADS=8: the lbfgs fit of the logistic regression changes
in the last digits with the BLAS thread count.
"""

import hashlib
import json
import sys
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from codebase.experiments.acceptance import acceptance
from codebase.experiments.cross_validation import (
    calibrate_out_of_fold,
    class_frequencies,
    fit_and_predict,
    out_of_fold_predictions,
    postprocess_cells,
)
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.member_screen import (
    BLEND,
    CYTOTOXIC,
    GROUP,
    load_current_best,
    pipeline_cells,
    pipeline_temperatures,
    sample_diagnostics,
    score_cells,
    test_inputs,
    with_member,
)
from codebase.experiments.metrics import confusion_table
from codebase.experiments.sweep import Sweep
from codebase.features.composition_shift import CompositionShift
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.models.annotation.adapted_logreg import AdaptationConfig, AdaptedLogReg
from codebase.models.annotation.cytotoxic import CytotoxicSpecialist
from codebase.models.annotation.specialist import GroupSpecialist, specialist_cache_config

ADAPTATIONS = {
    **{
        f"pseudo_tau{tau:g}_lam{lam:g}": AdaptationConfig(threshold=tau, weight=lam)
        for tau in [0.0, 0.8, 0.95]
        for lam in [0.25, 0.5, 1.0]
    },
    **{f"shift_gamma{g:g}": AdaptationConfig(shift_gamma=g) for g in [0.5, 1.0]},
}
SPECIALIST_SHIFTS = [0.5, 1.0]
REFERENCE = "reference"
CONFUSIONS = [
    ("T_cells", "NK_cells"),
    ("NK_cells", "T_cells"),
    ("Myofibroblasts", "T_cells"),
    ("T_cells", "Myofibroblasts"),
]
TEST_SAMPLE = "s5"


def probability_table(cells: np.ndarray, data) -> pd.DataFrame:
    return pd.DataFrame(cells, index=data.adata.obs_names, columns=CELL_TYPES)


def fingerprint(table: pd.DataFrame) -> str:
    return hashlib.sha256(np.ascontiguousarray(table.to_numpy()).tobytes()).hexdigest()[:16]


def confusion_counts(cells: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    table = confusion_table(cells, labels)
    return {f"{true}->{pred}": int(table.loc[true, pred]) for true, pred in CONFUSIONS}


def evaluate(sweep, label, cells, test_cells, test, test_members, sc, bulk, folds) -> None:
    metrics, fold_scores, bulk_pred = score_cells(cells, sc, bulk, folds)
    metrics.update(confusion_counts(cells, sc.labels()))
    metrics.update(sample_diagnostics(test_cells, test_members, test.samples, TEST_SAMPLE))
    sweep.record(label, {"label": label}, metrics, fold_scores)
    run_dir = sweep.run_dir(label)
    np.savez_compressed(run_dir / "oof_cells.npz", probs=cells)
    np.savez_compressed(run_dir / "test_cells.npz", probs=test_cells)
    bulk_pred.to_csv(run_dir / "oof_bulk.csv")
    sweep.log.info(
        f"{label}: S_pooled {metrics['S_pooled']:.5f} (cell {metrics['cell_term_pooled']:.5f}, "
        f"bulk {metrics['bulk_term_pooled']:.5f}), S_weighted {metrics['S_weighted']:.5f}, "
        f"folds {' '.join(f'{s:.5f}' for s in fold_scores['S'])}, "
        f"{TEST_SAMPLE} NK share {metrics[f'{TEST_SAMPLE}_nk_share']:.4f}, disagreement "
        f"{metrics[f'{TEST_SAMPLE}_scanvi_logreg_disagreement']:.4f}"
    )


def adapted_member(name, adaptation, sc, test, folds, oof_probs, test_probs, log):
    """Out-of-fold and test probabilities of the adapted logreg, both temperature-scaled."""
    config = BLEND.logreg
    cache_config = {
        **asdict(config),
        "adaptation": asdict(adaptation),
        "target_probs": fingerprint(oof_probs),
    }
    start = time.time()
    oof = out_of_fold_predictions(
        "adapted_logreg",
        partial(AdaptedLogReg, config, adaptation, oof_probs),
        cache_config,
        sc,
        folds,
        config.seed,
        log,
    )
    member, temperature = calibrate_out_of_fold(oof, sc, "none")
    log(f"{name}: out-of-fold fits {time.time() - start:.0f} s, temperature {temperature:.3f}")
    start = time.time()
    _, raw = fit_and_predict(
        partial(AdaptedLogReg, config, adaptation, test_probs), sc, test, config.seed
    )
    test_member = postprocess_cells(
        raw, test.samples, temperature, class_frequencies(sc.labels()), "none"
    )
    log(f"{name}: test fits {time.time() - start:.0f} s")
    return member, test_member


def shifted_specialists(gamma, sc, test, folds, oof_probs, test_probs, log):
    """Out-of-fold and test predictions of both specialists with the composition shift removed."""
    specialists = {
        "specialist": (
            partial(GroupSpecialist, GROUP, stress_feature=True),
            specialist_cache_config(GROUP, stress_feature=True),
        ),
        "cytotoxic": (partial(CytotoxicSpecialist, CYTOTOXIC), asdict(CYTOTOXIC)),
    }
    predictions = {}
    for name, (model, config) in specialists.items():
        start = time.time()
        cache_config = {
            **config,
            "composition_shift": gamma,
            "target_probs": fingerprint(oof_probs),
        }
        predictions[name] = out_of_fold_predictions(
            name,
            partial(model, composition_shift=CompositionShift(gamma, oof_probs)),
            cache_config,
            sc,
            folds,
            0,
            log,
        ).probs
        _, predictions[f"{name}_test"] = fit_and_predict(
            partial(model, composition_shift=CompositionShift(gamma, test_probs)), sc, test, 0
        )
        log(f"{name} with composition shift {gamma:g}: {time.time() - start:.0f} s")
    return predictions


def compare(sweep) -> None:
    def folds_of(label):
        return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)

    rows = {}
    for path in sorted(sweep.metrics_dir.glob("*.json")):
        if path.stem == REFERENCE:
            continue
        result = acceptance(folds_of(path.stem), folds_of(REFERENCE))
        without_p7 = acceptance(folds_of(path.stem), folds_of(REFERENCE), excluded_fold="P7")
        result["delta_S_pooled_without_P7"] = without_p7["delta_S_pooled_without_P7"]
        rows[path.stem] = result
    (sweep.output_dir / "comparison.json").write_text(json.dumps(rows, indent=2))
    if rows:
        table = pd.DataFrame(rows).T.sort_values("delta_S_pooled")
        sweep.log.info(f"acceptance against {REFERENCE}:\n{table.to_string()}")


def main() -> None:
    sweep = Sweep(Path(__file__).stem)
    log = sweep.log.info
    sc, bulk = load_single_cell("train"), load_bulk("train")
    test = load_single_cell("test")
    folds = leave_one_patient_out(sc)
    labels = sc.labels()

    inputs = load_current_best(sc, folds, log)
    reference_cells = pipeline_cells(inputs, labels)
    reference_test = test_inputs(sc, test, inputs)
    reference_test_cells = pipeline_cells(
        reference_test, None, temperatures=pipeline_temperatures(inputs, labels)
    )
    if not sweep.is_done(REFERENCE):
        evaluate(
            sweep,
            REFERENCE,
            reference_cells,
            reference_test_cells,
            test,
            reference_test,
            sc,
            bulk,
            folds,
        )
    oof_probs = probability_table(reference_cells, sc)
    test_probs = probability_table(reference_test_cells, test)

    prefixes = sys.argv[1:] or [""]
    for name, adaptation in ADAPTATIONS.items():
        if sweep.is_done(name) or not any(name.startswith(p) for p in prefixes):
            continue
        member, test_member = adapted_member(
            name, adaptation, sc, test, folds, oof_probs, test_probs, log
        )
        adapted = with_member(inputs, "logreg", member)
        adapted_test = with_member(reference_test, "logreg", test_member)
        cells = pipeline_cells(adapted, labels)
        test_cells = pipeline_cells(
            adapted_test, None, temperatures=pipeline_temperatures(adapted, labels)
        )
        evaluate(sweep, name, cells, test_cells, test, adapted_test, sc, bulk, folds)

    for gamma in SPECIALIST_SHIFTS:
        names = [f"shift_specialists_gamma{gamma:g}", f"shift_all_gamma{gamma:g}"]
        if all(sweep.is_done(n) for n in names) or not any(
            n.startswith(p) for n in names for p in prefixes
        ):
            continue
        shifted = shifted_specialists(gamma, sc, test, folds, oof_probs, test_probs, log)
        oof_inputs = replace(inputs, group=shifted["specialist"], cytotoxic=shifted["cytotoxic"])
        shifted_test = replace(
            reference_test, group=shifted["specialist_test"], cytotoxic=shifted["cytotoxic_test"]
        )
        member, test_member = adapted_member(
            f"shift_gamma{gamma:g}",
            AdaptationConfig(shift_gamma=gamma),
            sc,
            test,
            folds,
            oof_probs,
            test_probs,
            log,
        )
        variants = {
            names[0]: (oof_inputs, shifted_test),
            names[1]: (
                with_member(oof_inputs, "logreg", member),
                with_member(shifted_test, "logreg", test_member),
            ),
        }
        for name, (oof_variant, test_variant) in variants.items():
            if sweep.is_done(name):
                continue
            cells = pipeline_cells(oof_variant, labels)
            test_cells = pipeline_cells(
                test_variant, None, temperatures=pipeline_temperatures(oof_variant, labels)
            )
            evaluate(sweep, name, cells, test_cells, test, test_variant, sc, bulk, folds)
    compare(sweep)


if __name__ == "__main__":
    main()
