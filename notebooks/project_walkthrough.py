# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: ml4g_project2
#     language: python
#     name: python3
# ---

# %% [markdown]
# # ML4G Project 2: from a logistic-regression baseline to the submitted pipeline
#
# This notebook walks through the project in the order the work was done: what we tried, the
# result of every sweep, and why each configuration was kept or dropped. It only reads saved
# results. Every number below comes from a sweep in `sweeps/` and was copied from `logs/` into
# `notebooks/walkthrough_data/` by `notebooks/export_walkthrough_data.py`.
#
# **The task.** Two predictions are scored together:
#
# - **cell-type annotation** (WP 2.1): a distribution over 9 cell types for each of the 12,264
#   test cells (single-cell RNA-seq);
# - **bulk deconvolution** (WP 2.2): the cell-type proportions of each of the 20 test bulk
#   RNA-seq samples. Each one comes from a tissue sample whose single cells are also in the test
#   set.
#
# **The score.** Each row's error is its Brier score, the squared distance between the predicted
# and the true distribution. The two blocks are normalised by a fixed reference that uses no
# expression data (training class frequencies for the cells, the mean training proportions for
# the bulks):
#
# $$S = \tfrac12\,\bar B_\text{cell}/\bar B^0_\text{cell} + \tfrac12\,\bar B_\text{bulk}/\bar B^0_\text{bulk}.$$
#
# S = 1 is the reference and 0 is perfect. The course baseline on Kaggle is 0.301. We call the
# two halves the *cell term* and the *bulk term*.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

DATA = Path("walkthrough_data")
CELL_TYPES = [
    "T_cells",
    "B_cells",
    "Endothelial_cells",
    "Fibroblasts",
    "Plasmablasts",
    "Myofibroblasts",
    "NK_cells",
    "Myeloid_cells",
    "Mast_cells",
]
FOLDS = ["P1", "P2", "P3", "P4", "P7"]
SCORES = ["S_pooled", "cell_term_pooled", "bulk_term_pooled"]

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)
GREY = "#b9b8b3"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e5e0",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "font.size": 9,
    }
)
pd.set_option("display.precision", 4)


def sweep(name: str) -> pd.DataFrame:
    """Summary of a sweep: one row per configuration, sorted by S_pooled."""
    return pd.read_csv(DATA / "sweeps" / f"{name}.csv").sort_values("S_pooled")


def folds(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / "folds" / f"{name}.csv")


def table(frame: pd.DataFrame, columns: list[str], chosen: str | None = None, n: int | None = 10):
    """Show the top rows of a sweep; the row of the chosen configuration is highlighted."""
    shown = frame if n is None else frame.head(n)
    if chosen is not None and chosen not in shown["label"].values:
        shown = pd.concat([shown, frame[frame["label"] == chosen]])
    shown = shown[["label", *columns]].reset_index(drop=True)
    for column in shown.select_dtypes("float"):
        values = shown[column].dropna()
        if len(values) and (values == values.round()).all() and column not in SCORES:
            shown[column] = shown[column].astype("Int64")

    def highlight(row):
        colour = "background-color: #fde3d6; font-weight: bold" if row["label"] == chosen else ""
        return [colour] * len(row)

    return shown.style.apply(highlight, axis=1).format(precision=4).hide(axis="index")


def best_per(frame: pd.DataFrame, axis: str, score: str = "S_pooled") -> pd.DataFrame:
    """Best score for every value of one sweep axis (all other axes free)."""
    return frame.groupby(axis, dropna=False)[score].min().to_frame(f"best {score}")


# %% [markdown]
# ## 1. The data and how we validate
#
# The training data are 21,198 annotated cells from 6 samples of 5 patients (P7 contributes s7
# and s8) and 12 bulk samples with known proportions (two replicates per sample). The test data
# are 4 samples from 3 new patients (s5, s6, and s9 + s10).

# %%
train_counts = pd.read_csv(DATA / "train_cell_counts.csv", index_col="sample")
composition = train_counts[CELL_TYPES].div(train_counts[CELL_TYPES].sum(axis=1), axis=0)
display(train_counts.assign(total=train_counts[CELL_TYPES].sum(axis=1)))

palette = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED, GREY]
fig, ax = plt.subplots(figsize=(7, 2.8))
left = np.zeros(len(composition))
for cell_type, colour in zip(CELL_TYPES, palette):
    ax.barh(
        composition.index,
        composition[cell_type],
        left=left,
        color=colour,
        label=cell_type,
        edgecolor="white",
        linewidth=1,
    )
    left += composition[cell_type].to_numpy()
ax.invert_yaxis()
ax.set_xlabel("fraction of the sample's cells")
ax.set_title("Training samples differ strongly in composition")
ax.legend(ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.3), loc="upper center", frameon=False)
ax.grid(False)
plt.show()

# %% [markdown]
# The samples differ strongly in composition (s3 is 34 % Fibroblasts, s2 is 18 % Mast cells),
# and every test patient is new. We therefore validate by **leave-one-patient-out
# cross-validation** (5 folds: P1, P2, P3, P4, P7). The held-out patient's cells and bulks are
# predicted by models fit on the other four patients, both tasks use the same folds, and the
# held-out patient's predicted cells feed its own deconvolution, as they do at test time.
# A random split of cells would leak patient effects and overestimate the score.
#
# A few exploratory checks before any modelling decided the architecture:
#
# | Observation | Consequence |
# |---|---|
# | Every training bulk proportion is an exact fraction of a cell count (677–1101 cells) | bulks are mixtures of whole cells, so the signature must hold mean counts per cell |
# | Single-cell and bulk differ by a per-gene bias (log-ratio SD ≈ 0.75, stable across samples) | learn a per-gene sc → bulk correction on the training bulks |
# | Predicting each bulk by its own sc sample's true composition gives Brier 0.018, bulk-only NNLS 0.131 | the cell annotation drives the deconvolution |
#
# **Ranking metric.** A fold holds only 2–4 bulks, and P1's in-fold bulk reference Brier is tiny
# (0.017 against 0.06–0.15 for the other folds). Dividing by it gives P1 a bulk term of 1.5 for
# an ordinary error. We therefore rank by **S_pooled**: total Brier over all held-out rows
# divided by the total reference Brier, as Kaggle does over the 20 test bulks. The per-fold mean
# and SD are still reported.

# %%
baseline_folds = folds("2026_11_20_logreg_prior_baseline")
baseline_folds = baseline_folds[baseline_folds["label"] == "hvg2000_C1.0_std1_emnone"]
display(baseline_folds.set_index("fold")[["S", "cell_term", "bulk_term", "accuracy"]])

# %% [markdown]
# ## 2. Baseline: logistic regression + composition prior (sweep `2026_11_20_logreg_prior_baseline`)
#
# - **Cells:** multinomial logistic regression on log-CP10k expression of highly variable genes
#   (HVGs), with a temperature fit on the pooled out-of-fold predictions (minimising the Brier
#   score).
# - **Bulk:** each bulk replicate is predicted as the mean predicted cell distribution of its
#   single-cell sample.
# - **Grid (96 configurations):** HVGs {1000, 2000, 4000, all} × C {0.01, 0.05, 0.2, 1} × gene
#   standardisation {on, off} × EM prior shift (Saerens et al. 2002) {none, before, after the
#   temperature}.

# %%
baseline = sweep("2026_11_20_logreg_prior_baseline")
BASELINE = "hvg2000_C1.0_std1_emnone"
display(
    table(
        baseline, ["n_hvg", "C", "standardise", "prior_shift", *SCORES, "accuracy_mean"], BASELINE
    )
)
display(
    pd.concat(
        [
            best_per(baseline, axis).rename_axis("value").assign(axis=axis)
            for axis in ["n_hvg", "C", "standardise", "prior_shift"]
        ]
    )
    .reset_index()
    .set_index(["axis", "value"])
)

# %%
fig, ax = plt.subplots(figsize=(6, 2.6))
for position, (shift, colour) in enumerate(zip(["none", "before", "after"], [BLUE, YELLOW, RED])):
    values = baseline.loc[baseline["prior_shift"] == shift, "S_pooled"]
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(values))
    ax.scatter(values, position + jitter, s=14, color=colour)
ax.set_yticks(range(3), ["no EM", "EM before T", "EM after T"])
ax.set_xlabel("S_pooled (lower is better)")
ax.set_title("EM prior shift hurts in every configuration (32 configurations each)")
plt.show()

# %% [markdown]
# **Decision:** 2000 HVGs, C = 1, standardised genes, no EM, S_pooled **0.137**.
#
# - The hyperparameters barely matter: the top 12 configurations lie within 0.137–0.141, less
#   than the fold-to-fold spread.
# - EM prior shift hurts everywhere. On s2 it inflates the Myofibroblast prior from 0.06 to
#   0.19–0.39 through the T ↔ Myofibroblast confusion, so it was dropped.
# - The pooled temperature is not optimistic: fit on four folds and applied to the fifth, S is
#   0.1353 against 0.1366.
# - **The bulk term (0.156) is larger than the cell term (0.118).** Improving the bulk model is
#   the next step.


# %%
def confusion_plot(name: str, title: str) -> None:
    confusion = pd.read_csv(DATA / "confusion" / f"{name}.csv", index_col=0)
    recall = confusion.div(confusion.sum(axis=1), axis=0)
    _, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.imshow(recall, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CELL_TYPES)):
        for j in range(len(CELL_TYPES)):
            count = confusion.iat[i, j]
            if count:
                ax.text(
                    j,
                    i,
                    count,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if recall.iat[i, j] > 0.6 else "#0b0b0b",
                )
    short = [c.replace("_cells", "").replace("_", " ") for c in CELL_TYPES]
    ax.set_xticks(range(9), short, rotation=45, ha="right")
    ax.set_yticks(range(9), short)
    ax.set_xlabel("predicted (argmax)")
    ax.set_ylabel("true")
    ax.set_title(title)
    ax.grid(False)
    plt.show()


confusion_plot("baseline", "Baseline, out of fold (cell counts; colour = row fraction)")

# %% [markdown]
# The main errors are NK → T (303 of 1274 NK cells), T → NK, and Myofibroblast → T (110 of 343).
# A T ↔ Myofibroblast confusion is biologically odd. We come back to it in section 4.

# %% [markdown]
# ## 3. Bulk deconvolution: prior-regularised W-CLS (sweep `2026_11_20_wcls_deconvolution`)
#
# For a bulk with counts $y$, a signature $S$ (mean counts per cell, genes × 9 types) and the
# predicted composition $p_0$ of its single-cell sample, we solve
#
# $$\min_{p,\,c}\ \|W(y - c\,S p)\|^2 + \lambda c^2 \|p - p_0\|^2 \quad \text{s.t. } p \ge 0,\ \textstyle\sum p = 1,$$
#
# where $c$ is the unknown scale of the bulk. With $q = c\,p$ this is a non-negative least-squares
# problem, and $\lambda = 0$ is plain weighted constrained least squares (W-CLS, see the
# deconvolution review in NAR 2024). The cell predictions are fixed to the baseline. Axes
# (576 configurations):
#
# - **signature source:** *pooled* (all training cells of a type) or *own sample* (the bulk's own
#   single-cell sample, each cell weighted by its predicted probabilities);
# - **markers:** Wilcoxon top-k per type, k ∈ {10, 25, 50, 100, 200, all}, optionally only
#   exclusive genes (fold change ≥ 2 or 4 against the second-best type);
# - **gene weights W:** none, Poisson, or inverse residual variance across the training bulks;
# - **λ** ∈ {0, 0.001, 0.01, 0.1, 1, 10}.

# %%
wcls = sweep("2026_11_20_wcls_deconvolution")
WCLS = "sigown_kall_fcnone_wivar_lam0"
display(
    table(
        wcls,
        [
            "signature_source",
            "n_markers",
            "fold_change",
            "weighting",
            "lam",
            *SCORES,
            "condition_number_mean",
        ],
        WCLS,
    )
)
axes = ["signature_source", "weighting", "lam", "n_markers", "fold_change"]
display(
    pd.concat(
        [best_per(wcls, a, "bulk_term_pooled").rename_axis("value").assign(axis=a) for a in axes]
    )
    .reset_index()
    .set_index(["axis", "value"])
)

# %%
fig, axs = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
for source, colour in [("own_sample", BLUE), ("pooled", ORANGE)]:
    subset = wcls[
        (wcls["signature_source"] == source)
        & wcls["n_markers"].isna()
        & wcls["fold_change"].isna()
        & (wcls["weighting"] == "inverse_variance")
    ]
    subset = subset.sort_values("lam")
    axs[0].plot(
        subset["lam"] + 1e-4,
        subset["bulk_term_pooled"],
        marker="o",
        color=colour,
        label=source.replace("_", " "),
    )
axs[0].set_xscale("log")
axs[0].set_xlabel("λ (+1e-4 so that λ = 0 is shown)")
axs[0].set_ylabel("bulk term (pooled)")
axs[0].set_title("All genes, inverse-variance weights")
axs[0].legend(frameon=False)

own = wcls[
    (wcls["signature_source"] == "own_sample")
    & (wcls["lam"] == 0)
    & (wcls["weighting"] == "inverse_variance")
]
for fc, colour, name in [
    (np.nan, BLUE, "all overlapping markers"),
    (2.0, AQUA, "exclusive, FC ≥ 2"),
    (4.0, VIOLET, "exclusive, FC ≥ 4"),
]:
    part = own[own["fold_change"].isna()] if np.isnan(fc) else own[own["fold_change"] == fc]
    axs[1].scatter(
        part["condition_number_mean"], part["bulk_term_pooled"], color=colour, s=22, label=name
    )
axs[1].set_xlabel("condition number of S")
axs[1].set_title("Better conditioning ≠ better estimates")
axs[1].legend(frameon=False, fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Decision:** own-sample signature, all genes, inverse-variance weights, λ = 0. Bulk term
# 0.156 → **0.025** and S_pooled 0.137 → **0.071**.
#
# - **The own-sample signature is the decisive choice** (best bulk term 0.025 against 0.112
#   pooled). Each bulk is a mixture of cells from its own tissue sample, so that sample's cells
#   describe it far better than a reference pooled over other patients.
# - **Exclusive markers lower the condition number (55 → 11–14) but give worse estimates.**
#   NK/T and Myofibroblast/Fibroblast have no exclusive markers, and discarding genes costs more
#   than the collinearity does.
# - **Almost no regularisation is needed** (λ ≤ 0.001), because the own-sample signature already
#   carries the predicted composition. The neighbours of the chosen configuration score
#   0.025–0.031, so the choice from 576 configurations on 12 bulks is not luck.
#
# Now the cell term (0.118) is five times the bulk term, so the next step is the annotation.

# %% [markdown]
# ## 4. Better annotation: scANVI and blending (sweeps `2026_11_20_scanvi_ensemble`, `2026_11_20_blend_smoothing`)
#
# **What the errors were.** 271 of the 343 "Myofibroblast" cells look like T cells (CD3D, IL7R,
# PTPRC) but strongly express the dissociation-stress program (FOS in 96 % against 51 % of T
# cells; JUN, EGR1, HSPA1A/B; van den Brink et al. 2017). Only 72 are stromal. So we keep the
# stress genes: regressing them out, a common preprocessing step, would erase the signal that
# defines this label. The NK ↔ T errors are cells expressing both CD3D and NKG7/GNLY (cytotoxic,
# NKT-like) and are largely intrinsic.
#
# **Models.** From here on every model is scored end to end, with its out-of-fold cell
# probabilities also driving the W-CLS model from section 3.
#
# - **scANVI** (scvi-tools): scVI on raw counts with the sample as batch key, then semi-supervised
#   label transfer. This is our batch correction. It is transductive: the held-out patient's
#   cells (in CV) or the test cells (final fit) are unlabelled training input. It is deterministic
#   on the GPU (fixed seeds, deterministic kernels).
# - **Blend:** a convex combination of temperature-scaled models, followed by a new temperature,
#   because a linear pool is under-confident.
# - **Harmony + kNN classifier and neighbourhood smoothing** (second sweep).

# %%
ensemble = sweep("2026_11_20_scanvi_ensemble")
SCANVI_BLEND = "scanvi_hvg2000_lat30_w0.6"
display(table(ensemble, ["n_hvg", "n_latent", "scanvi_weight", *SCORES], SCANVI_BLEND, n=8))

fig, ax = plt.subplots(figsize=(6, 2.8))
for (hvg, latent), colour in zip(
    [(2000, 30), (2000, 10), (4000, 30), (4000, 10)], [BLUE, AQUA, ORANGE, YELLOW]
):
    curve = ensemble[(ensemble["n_hvg"] == hvg) & (ensemble["n_latent"] == latent)]
    curve = curve.sort_values("scanvi_weight")
    ax.plot(
        curve["scanvi_weight"],
        curve["S_pooled"],
        marker="o",
        ms=4,
        color=colour,
        label=f"{hvg} HVGs, {latent} latent",
    )
logreg_only = ensemble.loc[ensemble["label"] == "logreg_only", "S_pooled"].iloc[0]
ax.axhline(logreg_only, color=GREY, linestyle="--", linewidth=1)
ax.text(0.12, logreg_only + 0.001, "logistic regression alone", fontsize=7, color="#52514e")
ax.set_xlabel("scANVI weight in the blend (1 = scANVI alone)")
ax.set_ylabel("S_pooled")
ax.set_ylim(0.045, 0.095)
ax.legend(frameon=False, fontsize=7)
ax.set_title("scANVI + logistic regression beats either model alone")
plt.show()

# %%
smoothing = sweep("2026_11_20_blend_smoothing")
display(
    table(
        smoothing,
        ["weight_scanvi", "weight_logreg", "weight_knn", "smooth_k", "smooth_alpha", *SCORES],
        n=6,
    )
)

# %% [markdown]
# **Decision:** 0.6 scANVI (2000 HVGs, 30 latent dimensions) + 0.4 logistic regression,
# S_pooled **0.0508**.
#
# - scANVI alone (0.058) beats logistic regression (0.071), but it is sensitive to its settings:
#   4000 HVGs give 0.071–0.088.
# - The blend halves the bulk term (0.027 → 0.013). The bulk term turned out to be sensitive to
#   how confident the cell weights entering the own-sample signature are.
# - The best kNN + smoothing variant is 0.0503, a 0.0005 gain found among 25 more configurations
#   with two more models. That is within selection noise, so we kept the simpler two-model blend.

# %%
confusion_plot("scanvi_blend", "0.6 scANVI + 0.4 logistic regression, out of fold")

# %% [markdown]
# ## 5. Averaging scANVI seeds (sweep `2026_11_20_scanvi_seeds`)
#
# Single scANVI seeds with identical settings scored S between 0.055 and 0.066 at almost the
# same accuracy (0.959–0.961). The difference is in the shape and calibration of the
# probabilities, which both the Brier score and the own-sample signature are sensitive to.
# Averaging the raw probabilities of the first n seeds should reduce this variance.

# %%
seeds = sweep("2026_11_20_scanvi_seeds")
SEEDS = "seeds5_w0.8"
best_seeds = seeds.loc[seeds.groupby("n_seeds")["S_pooled"].idxmin()]
display(
    table(best_seeds.sort_values("n_seeds"), ["n_seeds", "scanvi_weight", *SCORES], SEEDS, n=None)
)

fig, ax = plt.subplots(figsize=(6, 2.8))
for n, colour in zip(range(1, 6), [GREY, YELLOW, AQUA, BLUE, ORANGE]):
    curve = seeds[seeds["n_seeds"] == n].sort_values("scanvi_weight")
    ax.plot(
        curve["scanvi_weight"],
        curve["S_pooled"],
        marker="o",
        ms=3,
        color=colour,
        label=f"{n} seed{'s' if n > 1 else ''}",
    )
ax.set_xlabel("scANVI weight in the blend")
ax.set_ylabel("S_pooled")
ax.set_ylim(0.045, 0.075)
ax.legend(frameon=False, fontsize=7, ncol=5)
ax.set_title("More seeds: lower score and a larger optimal scANVI weight")
plt.show()

# %% [markdown]
# **Decision:** 5 seeds, scANVI weight 0.8, S_pooled **0.0485**. 4 seeds scored 0.0003 better,
# but that is noise, and more seeds is the variance-reducing choice. Section 10 revisits this
# with 15 seeds.

# %% [markdown]
# ## 6. Sharpness of the signature weights (sweep `2026_11_20_signature_sharpness`): rejected
#
# The own-sample signature weights each cell by its predicted probabilities. We tested tempering
# these weights separately from the calibrated cell probabilities, on the 1-seed blend of
# section 4: temperature 0 = hard labels, below 1 sharper, above 1 softer.

# %%
sharpness = sweep("2026_11_20_signature_sharpness")
fig, ax = plt.subplots(figsize=(6, 2.8))
for cells, colour in [("logreg", GREY), ("scanvi", AQUA), ("blend", BLUE)]:
    curve = sharpness[(sharpness["cells"] == cells) & (sharpness["lam"] == 0)]
    curve = curve.sort_values("signature_temperature")
    ax.plot(
        curve["signature_temperature"],
        curve["bulk_term_pooled"],
        marker="o",
        ms=4,
        color=colour,
        label=cells,
    )
ax.set_yscale("log")
ax.set_xlabel("temperature of the signature weights (1 = calibrated probabilities)")
ax.set_ylabel("bulk term (log scale)")
ax.legend(frameon=False)
ax.set_title("The calibrated blend probabilities are already the best weights")
plt.show()
display(
    sharpness[sharpness["lam"] == 0]
    .pivot_table(index="signature_temperature", columns="cells", values="bulk_term_pooled")
    .round(4)
)

# %% [markdown]
# The optimum depends on how confident the input already is: about 0.5 for logistic regression,
# 0.75 for scANVI and 1 for the blend. Softer weights blur the type profiles until they are
# collinear. For the blend, temperature 1 is optimal, so **nothing changes**.

# %% [markdown]
# ## 7. A specialist for T / NK / Myofibroblasts (sweep `2026_11_20_group_specialist`): kept
#
# The base blend decides how much probability mass goes to the confusable group
# G = {T cells, NK cells, Myofibroblasts}. A logistic regression trained only on the training
# cells of G, on genes ranked within G, then redistributes that mass:
#
# $$p_\text{new}[G] = p[G].\text{sum}() \cdot \big((1-\beta)\,p[G]/p[G].\text{sum}() + \beta\, q[G]\big).$$
#
# Axes: group (with or without Fibroblasts), genes per type {50, 100}, curated module scores
# (stress, cytotoxic, …) on or off, and β.

# %%
specialist = sweep("2026_11_20_group_specialist")
SPECIALIST = "lym_g50_mod0_beta0.25"
display(
    table(
        specialist, ["group", "n_genes_per_type", "use_modules", "beta", *SCORES], SPECIALIST, n=8
    )
)

fig, ax = plt.subplots(figsize=(6, 2.8))
for (genes, modules), colour in zip(
    [(50, False), (50, True), (100, False), (100, True)], [BLUE, AQUA, ORANGE, YELLOW]
):
    curve = specialist[
        (specialist["group"] == "lym")
        & (specialist["n_genes_per_type"] == genes)
        & (specialist["use_modules"] == modules)
    ].sort_values("beta")
    ax.plot(
        curve["beta"],
        curve["S_pooled"],
        marker="o",
        ms=4,
        color=colour,
        label=f"{genes} genes/type{', modules' if modules else ''}",
    )
base = specialist.loc[specialist["label"] == "base", "S_pooled"]
if len(base):
    ax.axhline(base.iloc[0], color=GREY, linestyle="--", linewidth=1)
ax.set_xlabel("β (weight of the specialist inside the group)")
ax.set_ylabel("S_pooled")
ax.legend(frameon=False, fontsize=7)
ax.set_title("A small β helps; the specialist alone is worse than the base")
plt.show()

# %% [markdown]
# **Decision:** 50 genes per type, no modules, β = 0.25: S_pooled 0.0485 → **0.0475**.
#
# - Every variant with β ≤ 0.25 scores 0.0475–0.0479, so the gain is robust, and 4 of 5 folds
#   improve.
# - The gain is small because the stressed "Myofibroblasts" are only ~2 % of T-like cells. A
#   stress score separates them within each sample with AUC 0.94–0.998, but it still gives many
#   false positives.
# - Module scores and adding Fibroblasts to the group add nothing, so the simpler variant is used.

# %% [markdown]
# ## 8. A stricter rule for adopting changes
#
# From here on the gains were small, so every change must pass three tests against the current
# best (`codebase/experiments/acceptance.py`):
#
# 1. S_pooled improves;
# 2. at least 3 of 5 folds do not get worse;
# 3. S_pooled without P2 improves too.
#
# P2 has by far the worst cell term. Its sample is a stress outlier: 42 % of its T-like cells
# have a high stress score, against at most 21 % elsewhere and 6–13 % in the test samples. A
# change that only helps P2 says little about the test patients.

# %%
current = folds("2026_11_21_scanvi_15_seeds")
current = current[current["label"] == "seeds5_w0.8_beta0.25"].set_index("fold")
fig, ax = plt.subplots(figsize=(6, 2.4))
x = np.arange(len(FOLDS))
ax.bar(x - 0.18, current.loc[FOLDS, "cell_term"], width=0.34, color=BLUE, label="cell term")
ax.bar(x + 0.18, current.loc[FOLDS, "bulk_term"], width=0.34, color=ORANGE, label="bulk term")
ax.set_xticks(x, FOLDS)
ax.set_ylabel("normalised Brier")
ax.legend(frameon=False)
ax.set_title("P2 dominates the local cell term (current best, per fold)")
plt.show()

# %% [markdown]
# ## 9. Two ideas that were rejected
#
# ### 9a. Test cells in scANVI's unlabelled pool (sweep `2026_11_21_scanvi_test_pool`)
#
# The idea: give scANVI more unlabelled data in every fold by adding the Kaggle test cells to
# the held-out patient. This is allowed, since the test cells enter without labels exactly as in
# the final fit. Seeds 0–4 were retrained this way, and blend weight × β were re-swept.

# %%
pool = sweep("2026_11_21_scanvi_test_pool")
best_pool = pool.loc[pool.groupby("unlabelled_pool")["S_pooled"].idxmin()]
display(
    table(
        best_pool,
        ["unlabelled_pool", "scanvi_weight", "beta", *SCORES],
        "pool_target_w0.8_beta0.25",
        n=None,
    )
)

accuracy = pd.read_csv(DATA / "scanvi_seed_accuracy.csv")
fig, axs = plt.subplots(1, len(FOLDS), figsize=(9, 2.4), sharey=True)
for ax, fold in zip(axs, FOLDS):
    for position, (pool_name, colour) in enumerate([("target", BLUE), ("target_and_test", RED)]):
        values = accuracy[
            (accuracy["fold"] == fold)
            & (accuracy["unlabelled_pool"] == pool_name)
            & (accuracy["seed"] < 5)
        ]["accuracy"]
        ax.scatter(np.full(len(values), position), values, color=colour, s=16)
    ax.set_xticks([0, 1], ["fold only", "+ test"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_title(fold)
axs[0].set_ylabel("raw scANVI accuracy")
fig.suptitle("Seeds 0–4: adding the test cells hurts P2 and, for 3 seeds, P7", fontsize=9)
plt.tight_layout()
plt.show()
print(
    json.dumps(
        json.loads((DATA / "acceptance_test_pool.json").read_text())["test_pool_vs_baseline"],
        indent=1,
    )
)

# %% [markdown]
# **Rejected:** S_pooled 0.065–0.076 against 0.0475, failing all three tests. With s9/s10 in the
# pool, s7's endothelial cells get much more Myofibroblast probability (0.09 → 0.29). This blurs
# the own-sample signature, and P7's bulk term jumps from 0.009 to 0.099.
#
# **What this changed in the final fit.** CV only validates "one patient unlabelled at a time",
# whereas the final fit so far pooled all four test samples. We therefore added a final-fit
# protocol that fits scANVI **once per test patient** (section 11).
#
# ### 9b. A correction learned on simulated pseudobulks (sweep `2026_11_21_simulated_residual`)
#
# Pseudobulks were simulated from the real cells of each training sample. Their proportions are
# drawn from a Dirichlet around the sample composition (concentration 25–44, fit to the real
# replicates), with the gene bias and negative-binomial noise taken from the real bulks. On these
# simulations W-CLS reaches Brier ≈ 0.0011, against 0.0015 on the real bulks, so the
# simulations are realistic. Two uses were tested: (A) a ridge correction of the W-CLS estimate,
# trained on the simulations; (C) gene weights estimated from the simulated residuals.

# %%
simulated = sweep("2026_11_21_simulated_residual")
display(table(simulated, ["weights_from", "corrected", *SCORES], "weights_real_corr0", n=None))
display(pd.DataFrame(json.loads((DATA / "acceptance_simulated_residual.json").read_text())).T)

# %% [markdown]
# **Rejected:** all variants stay within 0.0001 of the baseline. Leaving one sample out picked
# "no correction" in 4 of 5 folds. The simulated gene weights improve S_pooled by 0.0001, but only
# 2 of 5 folds don't get worse. The remaining bulk error is sample-specific (annotation-driven
# signature error, replicate deviations), which a model that only sees the estimate and the
# composition cannot learn.

# %% [markdown]
# ## 10. Fifteen scANVI seeds (sweep `2026_11_21_scanvi_15_seeds`)
#
# Seeds 5–14 were trained with the validated setup. For 5, 10 and 15 averaged seeds, the blend
# weight and β were re-swept.

# %%
fifteen = sweep("2026_11_21_scanvi_15_seeds")
SUBMITTED = "seeds15_w0.8_beta0.25"
best_n = fifteen.loc[fifteen.groupby("n_scanvi_seeds")["S_pooled"].idxmin()]
display(
    table(
        best_n.sort_values("n_scanvi_seeds"),
        ["n_scanvi_seeds", "scanvi_weight", "beta", *SCORES],
        SUBMITTED,
        n=None,
    )
)
display(
    fifteen[fifteen["beta"] == 0.25]
    .pivot_table(index="scanvi_weight", columns="n_scanvi_seeds", values="S_pooled")
    .round(4)
)

# %%
target = accuracy[accuracy["unlabelled_pool"] == "target"]
fig, ax = plt.subplots(figsize=(7, 2.8))
for offset, fold, colour in zip(
    np.linspace(-0.3, 0.3, 5), FOLDS, [BLUE, ORANGE, AQUA, YELLOW, VIOLET]
):
    part = target[target["fold"] == fold]
    ax.plot(part["seed"] + offset * 0.3, part["accuracy"], "o", ms=4, color=colour, label=fold)
ax.axvspan(-0.5, 4.5, color="#f1f0ec", zorder=0)
ax.text(2, 0.905, "seeds 0–4", ha="center", fontsize=7, color="#52514e")
ax.set_xlabel("scANVI seed")
ax.set_ylabel("raw accuracy")
ax.legend(frameon=False, fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.42))
ax.set_title("P7 is bimodal across seeds; seeds 0–4 were all in the good mode")
plt.show()

per_fold = folds("2026_11_21_scanvi_15_seeds")
per_fold = per_fold[per_fold["label"].isin(["seeds5_w0.8_beta0.25", SUBMITTED])]
display(
    per_fold.pivot_table(
        index="fold", columns="label", values=["S", "cell_term", "bulk_term"]
    ).round(4)
)

# %% [markdown]
# **Result:** 15 seeds score 0.0485, worse than 5 seeds (0.0475), and the whole difference is
# P7. Three of the ten new seeds (6, 9 and 12) land in a bad P7 mode, while seeds 0–4 all
# happened to land in the good one. The five-seed score was a lucky draw, so **0.0485 is the
# honest local estimate**. The optimal weight (0.8–0.9) and β (0.25) did not move.
#
# **Decision:** use 15 seeds anyway. On the test set we cannot tell which seeds are in a bad
# mode, and averaging more seeds lowers the variance of the test prediction. This is the one
# change adopted without passing the acceptance rule, deliberately and for this reason.

# %%
display(pd.DataFrame(json.loads((DATA / "acceptance_15_seeds.json").read_text())).T.head(6))

# %% [markdown]
# ## 11. Final fit and the submission (sweep `2026_11_21_final_fit_protocols`)
#
# All models are refit on all training cells. The temperatures come from the 15-seed out-of-fold
# predictions. Two scANVI test protocols were fit:
#
# - **pooled:** all four test samples unlabelled at once;
# - **per patient:** one fit per test patient (s5; s6; s9 + s10), as in cross-validation.

# %%
protocols = json.loads((DATA / "protocol_comparison.json").read_text())
display(
    pd.DataFrame(
        {
            sample: {
                "argmax agreement": values["argmax_agreement"],
                "mean |Δ probability|": values["mean_abs_prob_difference"],
            }
            for sample, values in protocols["per_sample"].items()
        }
    ).T
)
print(
    f"mean squared difference of the bulk predictions: {protocols['bulk_mean_squared_difference']:.1e}"
)

# %% [markdown]
# The two protocols agree on 99.1 % of cells, and their bulk predictions are practically equal,
# so only the per-patient file, which mirrors cross-validation, was submitted.

# %%
test_composition = pd.read_csv(DATA / "test_predicted_composition.csv", index_col="sample")
test_composition = test_composition.loc[["s5", "s6", "s9", "s10"]]
fig, ax = plt.subplots(figsize=(7, 2.2))
left = np.zeros(len(test_composition))
for cell_type, colour in zip(CELL_TYPES, palette):
    ax.barh(
        test_composition.index,
        test_composition[cell_type],
        left=left,
        color=colour,
        label=cell_type,
        edgecolor="white",
        linewidth=1,
    )
    left += test_composition[cell_type].to_numpy()
ax.invert_yaxis()
ax.set_xlabel("mean predicted probability")
ax.set_title("Predicted composition of the test samples (submitted file)")
ax.legend(ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.35), loc="upper center", frameon=False)
ax.grid(False)
plt.show()

# %%
confusion_plot("submitted", "Submitted pipeline, out of fold")

errors = pd.read_csv(DATA / "submitted_bulk_squared_errors.csv", index_col="bulk")
fig, ax = plt.subplots(figsize=(6, 2.4))
mean_error = errors[CELL_TYPES].mean()
ax.bar([c.replace("_cells", "").replace("_", " ") for c in CELL_TYPES], mean_error, color=BLUE)
ax.set_ylabel("mean squared error")
ax.set_title("Remaining bulk error per cell type (out of fold, 12 training bulks)")
plt.xticks(rotation=45, ha="right")
plt.show()

# %% [markdown]
# **Kaggle:** the per-patient submission scored **0.05274** on the public leaderboard (computed
# on all test rows), against a local S_pooled of 0.0485. The gap is small, so the local
# validation tracks the leaderboard.
#
# One risk that local CV cannot measure remains. About 300 test cells (mostly s9/s10) look like
# pericytes or smooth muscle (ACTA2, TAGLN, RGS5 high; COL1A1, DCN, LUM low). The model calls
# most of them Myofibroblasts, but 19 of the 24 such training cells are labelled Fibroblasts. If
# the test labels followed that convention, these cells alone would cost about +0.02–0.03 in S.
# The observed gap of +0.004 suggests this worst case did not happen.

# %% [markdown]
# ## 12. Summary: the best model of every stage
#
# Every row is the best configuration of its sweep, chosen by S_pooled (out of fold,
# leave-one-patient-out). The highlighted row is the submitted pipeline.

# %%
stages = [
    (
        "2026_11_20_logreg_prior_baseline",
        BASELINE,
        "logistic regression; bulk = predicted composition",
    ),
    ("2026_11_20_wcls_deconvolution", WCLS, "+ own-sample W-CLS deconvolution"),
    ("2026_11_20_scanvi_ensemble", "scanvi_hvg2000_lat30_w1.0", "scANVI alone (1 seed) + W-CLS"),
    ("2026_11_20_scanvi_ensemble", SCANVI_BLEND, "0.6 scANVI + 0.4 logistic regression"),
    ("2026_11_20_blend_smoothing", smoothing["label"].iloc[0], "+ kNN and smoothing (not kept)"),
    ("2026_11_20_scanvi_seeds", SEEDS, "5 scANVI seeds, weight 0.8"),
    (
        "2026_11_20_signature_sharpness",
        "blend_sigT1_lam0",
        "signature sharpness, on the 1-seed blend: T = 1 already best",
    ),
    ("2026_11_20_group_specialist", SPECIALIST, "+ T/NK/Myofibroblast specialist, β 0.25"),
    (
        "2026_11_21_scanvi_test_pool",
        best_pool.sort_values("S_pooled")["label"].iloc[-1],
        "test cells in the scANVI pool (rejected)",
    ),
    (
        "2026_11_21_simulated_residual",
        simulated["label"].iloc[0],
        "simulated-pseudobulk gene weights (rejected)",
    ),
    ("2026_11_21_scanvi_15_seeds", SUBMITTED, "15 scANVI seeds (submitted)"),
]
rows = []
for name, label, description in stages:
    row = sweep(name).set_index("label").loc[label]
    rows.append(
        {"stage": description, "sweep": name, "label": label, **row[SCORES + ["S_mean", "S_std"]]}
    )
summary = pd.DataFrame(rows)
summary["Kaggle public"] = np.where(summary["label"] == SUBMITTED, 0.05274, np.nan)


def highlight_submitted(row):
    colour = "background-color: #fde3d6; font-weight: bold" if row["label"] == SUBMITTED else ""
    return [colour] * len(row)


display(
    summary.style.apply(highlight_submitted, axis=1)
    .format(precision=4, na_rep="")
    .hide(axis="index")
)

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
y = np.arange(len(summary))[::-1]
colours = [ORANGE if label == SUBMITTED else BLUE for label in summary["label"]]
ax.barh(y, summary["S_pooled"], color=colours, height=0.6)
for position, value in zip(y, summary["S_pooled"]):
    ax.text(value + 0.002, position, f"{value:.4f}", va="center", fontsize=7)
ax.set_yticks(y, summary["stage"], fontsize=7)
ax.set_xlabel("S_pooled (out of fold, lower is better)")
ax.set_title("From 0.137 to 0.0485 locally; 0.0527 on Kaggle (submitted pipeline in orange)")
plt.show()
