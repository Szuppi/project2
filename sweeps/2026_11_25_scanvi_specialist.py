"""A scANVI specialist for T cells, NK cells and Myofibroblasts, screened on three seeds.

Every specialist so far is a logistic regression on 50 genes per type. Here
the within-group model is a scANVI (`ScanviGroupSpecialist`) trained per fold
on the group's training cells (labelled) and the held-out patient's cells
that the current best's blend puts into the group (gate: P(T) + P(NK) +
P(Myo) > 0.5 in the out-of-fold blend, before any specialist). Genes are
the highly variable genes of the group's training cells (n_hvg 200, 500,
1000, 2000, 4000, or all 7,725), or the union of the logistic specialist's
50 Wilcoxon genes per type (`markers50`).

Every specialist fit (gene set x architecture x seed 0-2) is combined with
the current best's blend in four ways, each with beta 0.25, 0.5, 0.75, 1
(beta 1 replaces the within-group split of the gated cells), followed by
one temperature refit as in the entry script:

    after           blend -> group logreg -> cytotoxic -> scANVI specialist
    replace_group   blend -> scANVI specialist -> cytotoxic
    replace_cyto    blend -> group logreg -> scANVI specialist
    replace_both    blend -> scANVI specialist

In the two modes without the group logreg, the cells outside the gate keep
it (beta 0.25), so "replacing" means replacing it on the gated cells only.

The 3-seed mean of the specialist is scored as well (`mean3`). Each score is
also computed with P7's endothelial cells kept at the current best's
predictions (`_p7ref`). Every seed is compared with the current best (same
blend for every seed, so the seeds differ only in the specialist).

    python sweeps/2026_11_25_scanvi_specialist.py fit <arch> <gene set> ...
    python sweeps/2026_11_25_scanvi_specialist.py score

`fit` trains the listed specialists (cached in the prediction cache, so a
killed run resumes per finished configuration); `score` scores every cached
specialist that has no scores yet and writes the paired comparison.
"""

import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from run_submission import SubmissionConfig

from codebase.experiments.acceptance import acceptance
from codebase.experiments.calibration import apply_temperature, fit_temperature
from codebase.experiments.cell_pipeline import blend_out_of_fold
from codebase.experiments.cross_validation import _cache_dir, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.seed_screen import (
    ESCALATION_GAIN,
    Downstream,
    screen_scores,
    with_reference_p7_endothelial,
)
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.models.annotation.cytotoxic import NK_T
from codebase.models.annotation.scanvi import ScanviConfig
from codebase.models.annotation.scanvi_specialist import (
    ScanviGroupSpecialist,
    ScanviSpecialistConfig,
    gated_cells,
    scanvi_specialist_cache_config,
)
from codebase.models.annotation.specialist import LYMPHOID_CONFUSION, refine_with_specialist

CONFIG = SubmissionConfig()
GROUP = LYMPHOID_CONFUSION
GATE_THRESHOLD = 0.5
ARCHITECTURES = {
    "default": ScanviConfig(n_hvg=2000, n_latent=30),
    "arches": ScanviConfig(
        n_hvg=2000,
        n_latent=30,
        use_batch_norm="none",
        use_layer_norm="both",
        encode_covariates=True,
        dropout_rate=0.2,
    ),
}
GENE_SETS = {
    "hvg200": ("hvg", 200),
    "hvg500": ("hvg", 500),
    "hvg1000": ("hvg", 1000),
    "hvg2000": ("hvg", 2000),
    "hvg4000": ("hvg", 4000),
    "all": ("hvg", None),
    "markers50": ("markers", None),
}
SEEDS = [0, 1, 2]
MODES = ["after", "replace_group", "replace_cyto", "replace_both"]
BETAS = [0.25, 0.5, 0.75, 1.0]
CURRENT_BEST = "current_best"
NAME = Path(__file__).stem


def specialist_config(arch: str, gene_set: str, seed: int) -> ScanviSpecialistConfig:
    genes, n_hvg = GENE_SETS[gene_set]
    scanvi = replace(ARCHITECTURES[arch], n_hvg=n_hvg, seed=seed)
    return ScanviSpecialistConfig(
        scanvi=scanvi, group=GROUP, genes=genes, gate_threshold=GATE_THRESHOLD
    )


class Context:
    def __init__(self):
        self.sweep = Sweep(NAME)
        self.sc, self.bulk = load_single_cell("train"), load_bulk("train")
        self.folds = leave_one_patient_out(self.sc)
        self.base, _ = blend_out_of_fold(CONFIG.blend, self.sc, self.folds, self.sweep.log.info)
        self.downstream = Downstream(CONFIG, self.sc, self.folds)
        self.best_cells = self.downstream(self.base)
        self.gated = gated_cells(self.base, self.sc.adata.obs_names, GROUP, GATE_THRESHOLD)
        self.gate = np.isin(np.asarray(self.sc.adata.obs_names, dtype=str), self.gated)

    def oof(self, config: ScanviSpecialistConfig, fit: bool) -> np.ndarray | None:
        cache = scanvi_specialist_cache_config(config, self.gated)
        seed = config.scanvi.seed
        if (
            not fit
            and not (_cache_dir("scanvi_specialist", cache, self.folds, seed) / "oof.npz").exists()
        ):
            return None
        model = partial(ScanviGroupSpecialist, config, self.gated)
        return out_of_fold_predictions(
            "scanvi_specialist", model, cache, self.sc, self.folds, seed, self.sweep.log.info
        ).probs


def combine(ctx: Context, specialist: np.ndarray, mode: str, beta: float) -> np.ndarray:
    gate = ctx.gate.astype(float)
    d = ctx.downstream
    refined = ctx.base
    if mode in ("after", "replace_cyto"):
        refined = refine_with_specialist(refined, d.specialist, GROUP, CONFIG.beta)
    else:
        # the cells outside the gate keep the logistic group specialist
        refined = refine_with_specialist(refined, d.specialist, GROUP, CONFIG.beta, 1 - gate)
    if mode == "after":
        refined = refine_with_specialist(refined, d.cytotoxic, NK_T, CONFIG.cytotoxic_beta, d.gate)
    refined = refine_with_specialist(refined, specialist, GROUP, beta, gate)
    if mode == "replace_group":
        refined = refine_with_specialist(refined, d.cytotoxic, NK_T, CONFIG.cytotoxic_beta, d.gate)
    return apply_temperature(refined, fit_temperature(refined, d.labels))


def score(ctx: Context, label: str, record: dict, cells: np.ndarray) -> dict:
    metrics, fold_scores, _ = score_pipeline(ctx.sc, ctx.bulk, ctx.folds, cells, CONFIG.bulk)
    metrics.update(screen_scores(fold_scores))
    ctx.sweep.record(label, record, metrics, fold_scores)
    return metrics


def within_group(ctx: Context, specialist: np.ndarray) -> dict:
    """Brier and accuracy within the group on gated held-out cells whose label is in the group."""
    index = [CELL_TYPES.index(name) for name in GROUP]
    labels = ctx.sc.labels()
    cells = ctx.gate & np.isin(labels, index)
    onehot = (labels[cells, None] == np.array(index)[None, :]).astype(float)

    def brier(probs):
        probs = probs[cells][:, index]
        probs = probs / probs.sum(axis=1, keepdims=True)
        return float(((probs - onehot) ** 2).sum(axis=1).mean()), float(
            (probs.argmax(axis=1) == onehot.argmax(axis=1)).mean()
        )

    rows = {
        "scanvi_specialist": brier(specialist),
        "logreg_specialist": brier(ctx.downstream.specialist),
    }
    rows["blend"] = brier(ctx.base)
    rows["current_best"] = brier(ctx.best_cells)
    return {
        f"within_{name}_{k}": v[i]
        for name, v in rows.items()
        for i, k in enumerate(["brier", "acc"])
    }


def score_specialist(ctx: Context, name: str, specialist: np.ndarray, record: dict) -> None:
    log = ctx.sweep.log.info
    diagnostics = within_group(ctx, specialist)
    log(
        f"{name}: within-group (gated, true group) "
        + json.dumps({k: round(v, 4) for k, v in diagnostics.items()})
    )
    for mode in MODES:
        for beta in BETAS:
            label = f"{name}_{mode}_b{beta:g}"
            if ctx.sweep.is_done(f"{label}_p7ref"):
                continue
            cells = combine(ctx, specialist, mode, beta)
            rec = {**record, "mode": mode, "beta": beta, **diagnostics}
            m = score(ctx, label, rec, cells)
            p7 = score(
                ctx,
                f"{label}_p7ref",
                rec,
                with_reference_p7_endothelial(cells, ctx.best_cells, ctx.sc),
            )
            log(
                f"{label}: S {m['S_pooled']:.5f} w/o P7 {m['S_pooled_without_P7']:.5f} "
                f"S_w {m['S_weighted']:.5f} p7ref {p7['S_pooled']:.5f}"
            )


def fit(args: list[str]) -> None:
    ctx = Context()
    arch, gene_sets = args[0], args[1:]
    log = ctx.sweep.log.info
    log(f"gate: {ctx.gate.sum()} of {ctx.gate.size} cells")
    for gene_set in gene_sets:
        for seed in SEEDS:
            log(f"fit {arch} {gene_set} seed {seed}")
            ctx.oof(specialist_config(arch, gene_set, seed), fit=True)


def fold_scores(sweep: Sweep, label: str) -> pd.DataFrame:
    return pd.read_csv(sweep.metrics_dir / f"{label}_folds.csv", index_col=0)


def run_score() -> None:
    ctx = Context()
    sweep, log = ctx.sweep, ctx.sweep.log.info
    if not sweep.is_done(CURRENT_BEST):
        score(ctx, CURRENT_BEST, {"mode": "current_best"}, ctx.best_cells)
    p7_endo = (ctx.sc.patients == "P7") & (ctx.sc.labels() == CELL_TYPES.index("Endothelial_cells"))
    log(
        f"gate: {ctx.gate.sum()} cells; per fold "
        + json.dumps(pd.Series(ctx.gate).groupby(ctx.sc.patients).sum().astype(int).to_dict())
        + f"; P7 endothelial in gate {int((ctx.gate & p7_endo).sum())}"
    )
    gated_labels = pd.Series(np.array(CELL_TYPES)[ctx.sc.labels()[ctx.gate]]).value_counts()
    log("true labels of gated cells: " + json.dumps(gated_labels.to_dict()))

    for arch in ARCHITECTURES:
        for gene_set in GENE_SETS:
            seeds = {}
            for seed in SEEDS:
                probs = ctx.oof(specialist_config(arch, gene_set, seed), fit=False)
                if probs is None:
                    continue
                seeds[seed] = probs
                record = {"arch": arch, "gene_set": gene_set, "seed": seed}
                score_specialist(ctx, f"{arch}_{gene_set}_s{seed}", probs, record)
            if len(seeds) == len(SEEDS):
                mean = np.mean(list(seeds.values()), axis=0)
                record = {"arch": arch, "gene_set": gene_set, "seed": "mean3"}
                score_specialist(ctx, f"{arch}_{gene_set}_mean3", mean, record)
    compare(sweep)


def compare(sweep: Sweep) -> None:
    """Per (arch, gene set, mode, beta): seed gains against the current best and acceptance."""
    reference = fold_scores(sweep, CURRENT_BEST)
    ref = screen_scores(reference)
    ref_p7 = ref["S_pooled"]
    rows = []
    for arch in ARCHITECTURES:
        for gene_set in GENE_SETS:
            for mode in MODES:
                for beta in BETAS:
                    row = {"arch": arch, "gene_set": gene_set, "mode": mode, "beta": beta}
                    gains, gains_np7, gains_p7ref, accepted = [], [], [], []
                    for seed in SEEDS:
                        label = f"{arch}_{gene_set}_s{seed}_{mode}_b{beta:g}"
                        if not sweep.is_done(label):
                            continue
                        folds = fold_scores(sweep, label)
                        s = screen_scores(folds)
                        gains.append(ref["S_pooled"] - s["S_pooled"])
                        gains_np7.append(ref["S_pooled_without_P7"] - s["S_pooled_without_P7"])
                        gains_p7ref.append(
                            ref_p7 - screen_scores(fold_scores(sweep, f"{label}_p7ref"))["S_pooled"]
                        )
                        accepted.append(acceptance(folds, reference)["accepted"])
                        row[f"S_s{seed}"] = s["S_pooled"]
                    if not gains:
                        continue
                    mean_label = f"{arch}_{gene_set}_mean3_{mode}_b{beta:g}"
                    if sweep.is_done(mean_label):
                        folds = fold_scores(sweep, mean_label)
                        s = screen_scores(folds)
                        row["S_mean3"] = s["S_pooled"]
                        row["S_mean3_without_P7"] = s["S_pooled_without_P7"]
                        row["S_w_mean3"] = s["S_weighted"]
                        row["mean3_accepted"] = acceptance(folds, reference)["accepted"]
                        row["mean3_folds"] = " ".join(f"{v:.4f}" for v in folds["S"])
                    row.update(
                        n_seeds=len(gains),
                        mean_gain=float(np.mean(gains)),
                        seeds_improved=int(np.sum(np.array(gains) > 0)),
                        mean_gain_without_P7=float(np.mean(gains_np7)),
                        mean_gain_p7ref=float(np.mean(gains_p7ref)),
                        seeds_accepted=int(np.sum(accepted)),
                    )
                    row["escalate"] = bool(
                        row["mean_gain"] >= ESCALATION_GAIN
                        and row["seeds_improved"] >= 2
                        and row["mean_gain_without_P7"] > 0
                        and row["mean_gain_p7ref"] > 0
                    )
                    rows.append(row)
    table = pd.DataFrame(rows).sort_values("mean_gain", ascending=False)
    table.to_csv(sweep.output_dir / "paired_comparison.csv", index=False)
    pd.set_option("display.width", 250)
    columns = [
        "arch",
        "gene_set",
        "mode",
        "beta",
        "n_seeds",
        "mean_gain",
        "seeds_improved",
        "mean_gain_without_P7",
        "mean_gain_p7ref",
        "seeds_accepted",
        "S_mean3",
        "escalate",
    ]
    sweep.log.info(
        f"reference {CURRENT_BEST}: {json.dumps(ref)}\npaired comparison (top 40):\n"
        + table[[c for c in columns if c in table]].head(40).to_string()
    )


def main() -> None:
    pin_threads()
    if sys.argv[1] == "fit":
        fit(sys.argv[2:])
    elif sys.argv[1] == "score":
        run_score()
    else:
        raise SystemExit(f"unknown command {sys.argv[1]!r}")


if __name__ == "__main__":
    main()
