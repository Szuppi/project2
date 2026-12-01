"""Gradient boosting on genes as a third member of the s1 cell blend.

An earlier screen fit the same booster on 50 principal components. Here it sees
the log-CP10k values of the fold's 2000 HVGs, so that it can split on single
genes. The booster's settings are those of the earlier screen.

The member enters the pool with weight h, scANVI and the logistic regression
keep their 0.8 / 0.2 ratio, and the temperatures are refit. The weight for a
held-out patient is the one with the lowest S_pooled on the other four folds.
As elsewhere in the project, the temperatures are fit on all out-of-fold cells.

Decision rule, fixed before the first run: the member goes on to a test fit only
if the score with nested weights improves on s1 by at least 0.001, both as is
and with P7's endothelial cells kept at s1, and passes the acceptance rule and
guards (a) and (b) in both versions. Guard (c) needs test predictions and is
checked only after that. The scores with one fixed weight are reported for
information and are not used for the decision.

scANVI predictions are read from the cache. A cache miss stops the sweep.
"""

import json
import time

import numpy as np
from run_submission import SubmissionConfig
from sklearn.ensemble import HistGradientBoostingClassifier

from codebase.experiments.acceptance import acceptance, guards
from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import blend_components_out_of_fold
from codebase.experiments.cross_validation import summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.seed_screen import (
    Downstream,
    blended,
    screen_scores,
    with_reference_p7_endothelial,
)
from codebase.experiments.threads import pin_threads
from codebase.features.genes import select_hvgs
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.features.normalise import log_cp10k
from codebase.models.annotation.scanvi import ScanviAnnotator
from codebase.paths import SWEEP_OUTPUT_DIR

OUTPUT_DIR = SWEEP_OUTPUT_DIR / "2026_12_01_gene_boosting"
N_HVG = 2000
WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.3)
MIN_GAIN = 0.001
S1_SCORE = 0.0485258531595384


def forbid_training(*_):
    raise RuntimeError("scANVI prediction is not in the cache")


def boosted_out_of_fold(sc, folds) -> np.ndarray:
    labels, features = sc.labels(), log_cp10k(sc.adata.X)
    probs = np.zeros((len(labels), len(CELL_TYPES)))
    for fold in folds:
        held_out = fold.val_cells(sc)
        path = OUTPUT_DIR / f"hvg{N_HVG}_{fold.name}.npy"
        if not path.exists():
            start = time.time()
            genes = select_hvgs(sc.subset(~held_out).adata, N_HVG)
            dense = features[:, genes].toarray()
            model = HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.1,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=0,
            ).fit(dense[~held_out], labels[~held_out])
            fold_probs = np.zeros((held_out.sum(), len(CELL_TYPES)))
            fold_probs[:, model.classes_] = model.predict_proba(dense[held_out])
            np.save(path, fold_probs)
            print(f"{fold.name}: fit in {time.time() - start:.0f} s", flush=True)
        probs[held_out] = np.load(path)
        accuracy = (probs[held_out].argmax(axis=1) == labels[held_out]).mean()
        print(f"{fold.name}: accuracy {accuracy:.4f}", flush=True)
    return probs


def main() -> None:
    pin_threads()
    ScanviAnnotator.fit_predict = forbid_training
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = SubmissionConfig()
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds, labels = leave_one_patient_out(sc), sc.labels()
    members, _ = blend_components_out_of_fold(config.blend, sc, folds)
    downstream = Downstream(config, sc, folds)

    raw = boosted_out_of_fold(sc, folds)
    boosted = apply_temperature(raw, fit_temperature(raw, labels))
    brier = ((boosted - np.eye(len(CELL_TYPES))[labels]) ** 2).sum()
    print(f"member alone: accuracy {(raw.argmax(axis=1) == labels).mean():.4f}, Brier {brier:.0f}")

    def cells_with_member(weight: float) -> np.ndarray:
        scanvi_weight = config.blend.scanvi_weight
        mix = [(1 - weight) * scanvi_weight, (1 - weight) * (1 - scanvi_weight), weight]
        pool = [members["scanvi"], members["logreg"], boosted]
        return downstream(blended(pool, mix, labels))

    def fold_scores(cells: np.ndarray):
        return score_pipeline(sc, bulk, folds, cells, config.bulk)[1]

    reference = cells_with_member(0.0)
    reference_folds = fold_scores(reference)
    s1_score = summarise_folds(reference_folds)["S_pooled"]
    print(f"s1 {s1_score:.6f}, difference to the record {s1_score - S1_SCORE:.1e}", flush=True)
    if abs(s1_score - S1_SCORE) > 1e-9:
        raise RuntimeError("the reference does not reproduce s1")

    def compare(cells: np.ndarray) -> dict:
        scores = fold_scores(cells)
        return {
            **screen_scores(scores),
            "fold_gain": (reference_folds["S"] - scores["S"]).to_dict(),
            "acceptance": acceptance(scores, reference_folds),
            "guards": guards(cells, reference, scores, reference_folds, labels, sc.patients),
        }

    results = {}
    for version in ("as_is", "p7ref"):
        candidates = {weight: cells_with_member(weight) for weight in WEIGHTS}
        if version == "p7ref":
            candidates = {
                weight: with_reference_p7_endothelial(cells, reference, sc)
                for weight, cells in candidates.items()
            }
        scores = {weight: fold_scores(cells) for weight, cells in candidates.items()}
        nested, chosen = np.zeros_like(reference), {}
        for fold in folds:
            inner = {
                weight: summarise_folds(table.drop(index=fold.name))["S_pooled"]
                for weight, table in scores.items()
            }
            chosen[fold.name] = min(inner, key=inner.get)
            held_out = fold.val_cells(sc)
            nested[held_out] = candidates[chosen[fold.name]][held_out]
        result = compare(nested)
        gain = s1_score - result["S_pooled"]
        result["passed"] = bool(
            gain >= MIN_GAIN
            and result["acceptance"]["accepted"]
            and result["guards"]["guard_a"]
            and result["guards"]["guard_b"]
        )
        results[version] = {
            "nested_weights": chosen,
            "nested_gain": gain,
            "nested": result,
            "fixed_weights": {str(w): compare(candidates[w]) for w in WEIGHTS[1:]},
        }
        fixed = {w: round(r["S_pooled"], 5) for w, r in results[version]["fixed_weights"].items()}
        print(f"{version}: nested weights {chosen}, gain {gain:+.5f}, passed {result['passed']}")
        print(f"  acceptance {result['acceptance']}")
        print(f"  guards {result['guards']}")
        print(f"  fold gains {result['fold_gain']}")
        print(f"  S with one fixed weight {fixed}", flush=True)

    results["go_on_to_test_fit"] = all(results[v]["nested"]["passed"] for v in ("as_is", "p7ref"))
    print(f"go on to a test fit: {results['go_on_to_test_fit']}")
    (OUTPUT_DIR / "comparison.json").write_text(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
