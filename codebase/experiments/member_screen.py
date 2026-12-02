"""Out-of-fold building blocks of the current best cell pipeline, for screening new models.

The current best pipeline (s2_dev_best in `sweeps/named_submissions.py`) is

    pool [0.8 scANVI, 0.2 logreg] -> temperature -> group specialist (beta 0.25)
    -> cytotoxic specialist (beta 0.25 x soft gate) -> temperature.

`load_current_best` collects the out-of-fold inputs once, and
`pipeline_cells` reruns the downstream steps with an extra pool member of
weight h (the other members keep their 0.8 / 0.2 ratio) or with any of the
inputs replaced. With no changes it reproduces the out-of-fold predictions of
the entry script.

`headroom` is a cheap upper bound for a candidate member: the best pool
weight chosen on the same out-of-fold predictions that are scored, together
with the correlation of the candidate's log-odds with the current pipeline on
the two confusions that dominate the cell term (T vs NK, Myofibroblasts vs T).
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from functools import partial

import numpy as np
import pandas as pd

from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import (
    BlendConfig,
    _scanvi_seed_configs,
    _scanvi_test_predictions,
    blend_components_out_of_fold,
)
from codebase.experiments.cross_validation import (
    class_frequencies,
    fit_and_predict,
    out_of_fold_predictions,
    postprocess_cells,
)
from codebase.experiments.folds import Fold
from codebase.experiments.pipeline import blend, score_pipeline
from codebase.experiments.test_similarity import TEST_SIMILARITY_WEIGHTS, weighted_pooled_score
from codebase.features.io import CELL_TYPES, BulkData, SingleCellData
from codebase.models.annotation.cytotoxic import (
    NK_T,
    CytotoxicConfig,
    CytotoxicSpecialist,
    gate_weights,
)
from codebase.models.annotation.logreg import LogRegAnnotator
from codebase.models.annotation.specialist import (
    LYMPHOID_CONFUSION,
    GroupSpecialist,
    SpecialistConfig,
    refine_with_specialist,
    specialist_cache_config,
)

BLEND = BlendConfig(n_scanvi_seeds=15, scanvi_weight=0.8)
GROUP = SpecialistConfig(
    group=LYMPHOID_CONFUSION, n_genes_per_type=50, use_modules=False, C=0.01, seed=0
)
GROUP_BETA = 0.25
CYTOTOXIC = CytotoxicConfig(gate="soft", n_genes_per_type=50, use_modules=False, C=0.1, seed=0)
CYTOTOXIC_BETA = 0.25

CONFUSION_PAIRS = {"T_vs_NK": ("T_cells", "NK_cells"), "Myo_vs_T": ("Myofibroblasts", "T_cells")}


@dataclass
class PipelineInputs:
    """Temperature-scaled pool members and the specialists' out-of-fold predictions."""

    members: dict[str, np.ndarray]
    member_weights: dict[str, float]
    group: np.ndarray
    cytotoxic: np.ndarray
    gate: np.ndarray
    temperatures: dict = field(default_factory=dict)


def load_current_best(
    sc: SingleCellData, folds: list[Fold], log: Callable[[str], None] = print
) -> PipelineInputs:
    members, temperatures = blend_components_out_of_fold(BLEND, sc, folds, log)
    group = out_of_fold_predictions(
        "specialist",
        partial(GroupSpecialist, GROUP, stress_feature=True),
        specialist_cache_config(GROUP, stress_feature=True),
        sc,
        folds,
        GROUP.seed,
        log,
    ).probs
    cytotoxic = out_of_fold_predictions(
        "cytotoxic",
        partial(CytotoxicSpecialist, CYTOTOXIC),
        asdict(CYTOTOXIC),
        sc,
        folds,
        CYTOTOXIC.seed,
        log,
    ).probs
    weights = {"scanvi": BLEND.scanvi_weight, "logreg": 1 - BLEND.scanvi_weight}
    return PipelineInputs(
        members, weights, group, cytotoxic, gate_weights(sc, CYTOTOXIC.gate), temperatures
    )


def pipeline_cells(
    inputs: PipelineInputs,
    labels: np.ndarray | None,
    extra: np.ndarray | None = None,
    extra_weight: float = 0.0,
    temperatures: dict | None = None,
) -> np.ndarray:
    """Final cell probabilities, with an optional extra pool member of weight h.

    Out of fold, `labels` are given and the blend and final temperatures are
    refit. For new cells, `labels` is None and the temperatures (keys "blend"
    and "final", as stored by `pipeline_temperatures`) are applied.
    """
    parts = [inputs.members[name] for name in inputs.member_weights]
    mix = list(inputs.member_weights.values())
    if extra is not None and extra_weight > 0:
        parts.append(extra)
        mix = [(1 - extra_weight) * m for m in mix] + [extra_weight]
    pooled = blend(parts, mix)
    fitted = {} if temperatures is None else dict(temperatures)
    if labels is not None:
        fitted["blend"] = fit_temperature(pooled, labels)
    cells = apply_temperature(pooled, fitted["blend"])
    refined = refine_with_specialist(cells, inputs.group, GROUP.group, GROUP_BETA)
    refined = refine_with_specialist(refined, inputs.cytotoxic, NK_T, CYTOTOXIC_BETA, inputs.gate)
    if labels is not None:
        fitted["final"] = fit_temperature(refined, labels)
        if temperatures is not None:
            temperatures.update(fitted)
    return apply_temperature(refined, fitted["final"])


def pipeline_temperatures(
    inputs: PipelineInputs,
    labels: np.ndarray,
    extra: np.ndarray | None = None,
    extra_weight: float = 0.0,
) -> dict:
    """The blend and final temperatures that `pipeline_cells` fits out of fold."""
    temperatures = {}
    pipeline_cells(inputs, labels, extra, extra_weight, temperatures)
    return temperatures


def test_inputs(
    sc: SingleCellData, test_sc: SingleCellData, inputs: PipelineInputs
) -> PipelineInputs:
    """The pipeline inputs for the test cells: models refit on all training cells.

    scANVI is fit once per test patient (cached), and every member gets the
    temperature fitted on its out-of-fold predictions, as in `sweeps/f1_submission.py`.
    """
    train_prior = class_frequencies(sc.labels())
    _, logreg_raw = fit_and_predict(
        partial(LogRegAnnotator, BLEND.logreg), sc, test_sc, BLEND.logreg.seed
    )
    scanvi_raw = np.mean(
        [
            _scanvi_test_predictions(config, sc, test_sc, per_patient=True)
            for config in _scanvi_seed_configs(BLEND)
        ],
        axis=0,
    )
    members = {
        name: postprocess_cells(
            raw, test_sc.samples, inputs.temperatures[name], train_prior, "none"
        )
        for name, raw in [("scanvi", scanvi_raw), ("logreg", logreg_raw)]
    }
    _, group = fit_and_predict(
        partial(GroupSpecialist, GROUP, stress_feature=True), sc, test_sc, GROUP.seed
    )
    _, cytotoxic = fit_and_predict(
        partial(CytotoxicSpecialist, CYTOTOXIC), sc, test_sc, CYTOTOXIC.seed
    )
    return PipelineInputs(
        members,
        dict(inputs.member_weights),
        group,
        cytotoxic,
        gate_weights(test_sc, CYTOTOXIC.gate),
        dict(inputs.temperatures),
    )


def nk_share(cells: np.ndarray) -> float:
    """Mean P(NK | T or NK) over the cells whose T + NK probability exceeds 0.5."""
    t, nk = cells[:, CELL_TYPES.index("T_cells")], cells[:, CELL_TYPES.index("NK_cells")]
    gate = t + nk > 0.5
    return float((nk[gate] / (t[gate] + nk[gate])).mean())


def sample_diagnostics(
    cells: np.ndarray, inputs: PipelineInputs, samples: np.ndarray, sample: str
) -> dict[str, float]:
    """Label-free checks on one sample: NK share and scANVI vs logreg argmax disagreement."""
    mask = samples == sample
    scanvi, logreg = inputs.members["scanvi"][mask], inputs.members["logreg"][mask]
    return {
        f"{sample}_nk_share": nk_share(cells[mask]),
        f"{sample}_scanvi_logreg_disagreement": float(
            (scanvi.argmax(axis=1) != logreg.argmax(axis=1)).mean()
        ),
    }


def score_cells(
    cells: np.ndarray, sc: SingleCellData, bulk: BulkData, folds: list[Fold]
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """`score_pipeline` plus the test-similarity-weighted score."""
    metrics, fold_scores, bulk_pred = score_pipeline(sc, bulk, folds, cells)
    metrics.update(weighted_pooled_score(fold_scores, TEST_SIMILARITY_WEIGHTS))
    return metrics, fold_scores, bulk_pred


def pair_log_odds(probs: np.ndarray, pair: tuple[str, str]) -> np.ndarray:
    first, second = (CELL_TYPES.index(name) for name in pair)
    clipped = np.clip(probs, 1e-12, None)
    return np.log(clipped[:, first]) - np.log(clipped[:, second])


def log_odds_correlations(
    candidate: np.ndarray, reference: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    """Pearson correlation of the pair log-odds over the true cells of each pair."""
    correlations = {}
    for name, pair in CONFUSION_PAIRS.items():
        cells = np.isin(labels, [CELL_TYPES.index(t) for t in pair])
        a, b = pair_log_odds(candidate[cells], pair), pair_log_odds(reference[cells], pair)
        correlations[f"log_odds_corr_{name}"] = float(np.corrcoef(a, b)[0, 1])
    return correlations


def headroom(
    candidate: np.ndarray,
    inputs: PipelineInputs,
    sc: SingleCellData,
    bulk: BulkData,
    folds: list[Fold],
    weights: tuple[float, ...] = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4),
) -> dict:
    """In-sample best pool weight of a candidate member and its S_pooled gain at that weight."""
    labels = sc.labels()
    scores = {}
    for weight in weights:
        cells = pipeline_cells(inputs, labels, candidate, weight)
        scores[weight] = score_pipeline(sc, bulk, folds, cells)[0]["S_pooled"]
    best = min(scores, key=scores.get)
    result = {
        "best_weight": best,
        "gain": scores[best] - scores[0.0],
        "S_by_weight": {str(w): s for w, s in scores.items()},
        "accuracy": float((candidate.argmax(axis=1) == labels).mean()),
    }
    result.update(log_odds_correlations(candidate, pipeline_cells(inputs, labels), labels))
    return result


def with_member(inputs: PipelineInputs, name: str, probs: np.ndarray) -> PipelineInputs:
    """The same inputs with one pool member replaced."""
    return replace(inputs, members={**inputs.members, name: probs})
