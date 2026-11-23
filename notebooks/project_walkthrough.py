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
# result of every experiment, and why each configuration was kept or dropped. It only reads saved
# results. Every number below comes from a script in `sweeps/` (a *sweep*: a script that scores
# a grid of configurations of one method) and was copied from `logs/` into
# `notebooks/walkthrough_data/` by `notebooks/export_walkthrough_data.py`.
#
# **The task.** Two predictions are scored together:
#
# - **cell-type annotation** (WP 2.1): a probability distribution over 9 cell types for each of
#   the 12,264 test cells (single-cell RNA-seq: one gene-count vector per cell);
# - **bulk deconvolution** (WP 2.2): the cell-type proportions of each of the 20 test bulk
#   RNA-seq samples (bulk RNA-seq: one gene-count vector for a whole piece of tissue, i.e. the
#   summed expression of all its cells). Each bulk comes from a tissue sample whose single cells
#   are also in the test set.
#
# **The score.** Each predicted row (a cell, or a bulk) is compared with its true distribution
# by the **Brier score**, the squared distance between the two probability vectors,
# $B = \sum_k (p_k - y_k)^2$ (0 = perfect, 2 = maximally wrong). For a cell, $y$ is the one-hot
# vector of its true label; for a bulk, $y$ is its true proportions. The mean Brier of each
# block is divided by the mean Brier of a fixed *reference* prediction that uses no expression
# data at all (the training class frequencies for every cell, the mean training proportions for
# every bulk):
#
# $$S = \tfrac12\,\bar B_\text{cell}/\bar B^0_\text{cell} + \tfrac12\,\bar B_\text{bulk}/\bar B^0_\text{bulk}.$$
#
# S = 1 is as good as the reference and 0 is perfect; lower is better. The course baseline on
# Kaggle is 0.301. We call the two halves the **cell term** and the **bulk term**.
#
# **How to read the tables.** Every experiment below is shown the same way:
#
# 1. a table of the best configurations, sorted by score. The **best row is green**; the row of
#    the configuration we **chose is bold** and marked in the "chosen" column (when the two
#    differ, the text explains why);
# 2. where a sweep has several settings (*axes*), a second table gives, for every value of
#    every axis, the best score any configuration with that value reaches, with the other axes
#    free. It answers "does this setting matter?". Thick lines separate the axes.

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
BEST_ROW = "background-color: #c8e6c9; color: #0b0b0b"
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

# names shown in the tables instead of the column names of the saved results
NAMES = {
    "S_pooled": "CV score",
    "cell_term_pooled": "CV cell term",
    "bulk_term_pooled": "CV bulk term",
    "accuracy_mean": "accuracy (fold mean)",
    "S_mean": "fold mean of S",
    "S_std": "fold SD of S",
    "S": "S",
    "cell_term": "cell term",
    "bulk_term": "bulk term",
    "accuracy": "accuracy",
    "n_hvg": "HVGs",
    "C": "C",
    "standardise": "standardised",
    "signature_source": "signature from",
    "n_markers": "marker genes per type",
    "fold_change": "exclusive markers (fold change ≥)",
    "weighting": "gene weights",
    "lam": "λ",
    "condition_number_mean": "condition number",
    "n_latent": "latent dimensions",
    "scanvi_weight": "scANVI weight w",
    "weight_scanvi": "weight scANVI",
    "weight_logreg": "weight log. regression",
    "weight_knn": "weight kNN",
    "smooth_k": "smoothing k",
    "smooth_alpha": "smoothing α",
    "n_seeds": "seeds averaged",
    "n_scanvi_seeds": "seeds averaged",
    "group": "group G",
    "n_genes_per_type": "genes per type",
    "use_modules": "module scores",
    "beta": "β",
    "unlabelled_pool": "unlabelled scANVI input",
    "weights_from": "gene weights from",
    "corrected": "learned correction",
    "cells": "cell probabilities from",
    "signature_temperature": "signature temperature",
}
VALUES = {
    "signature_source": {"own_sample": "own sample", "pooled": "pooled"},
    "weighting": {"none": "none", "poisson": "Poisson", "inverse_variance": "inverse variance"},
    "group": {"lym": "T, NK, Myofibroblasts", "lymfib": "T, NK, Myofibroblasts, Fibroblasts"},
    "unlabelled_pool": {
        "target": "held-out patient",
        "target_and_test": "held-out patient + test cells",
    },
    "weights_from": {"real": "real bulks", "simulation": "simulated bulks"},
    "cells": {"logreg": "logistic regression", "scanvi": "scANVI", "blend": "blend"},
}
# what a missing value means in each column
MISSING = {"n_hvg": "all genes", "n_markers": "all genes", "fold_change": "no filter"}


def sweep(name: str) -> pd.DataFrame:
    """Summary of a sweep: one row per configuration, sorted by S_pooled."""
    return pd.read_csv(DATA / "sweeps" / f"{name}.csv").sort_values("S_pooled")


def folds(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / "folds" / f"{name}.csv")


def readable(frame: pd.DataFrame, missing: dict | None = None) -> pd.DataFrame:
    """Plain words for missing values, flags and category codes; integers without decimals."""
    shown = frame.copy()
    fill = {**MISSING, **(missing or {})}
    for column in shown.columns:
        values = shown[column]
        if values.dtype == bool:
            shown[column] = values.map({True: "yes", False: "no"})
        elif (
            values.dtype.kind in "if"
            and column not in SCORES
            and not column.startswith(("accuracy", "condition"))
        ):
            shown[column] = pd.Series(
                [v if pd.isna(v) else f"{v:g}" for v in values], index=values.index, dtype=object
            )
        if column in VALUES:
            shown[column] = shown[column].map(lambda v, c=column: VALUES[c].get(v, v))
        if column in fill:
            shown[column] = shown[column].astype(object).where(shown[column].notna(), fill[column])
    return shown


def table(frame, columns, chosen=None, n=10, caption="", missing=None):
    """Top rows of a sweep. The best row is green, the chosen one bold."""
    shown = frame if n is None else frame.head(n)
    if chosen is not None and chosen not in shown["label"].values:
        shown = pd.concat([shown, frame[frame["label"] == chosen]])
    best = frame["label"].iloc[0]
    labels = shown["label"].to_numpy()
    shown = readable(shown[columns], missing).reset_index(drop=True)
    if chosen is not None:
        shown.insert(0, "chosen", np.where(labels == chosen, "yes", "no"))

    def style(row):
        label = labels[row.name]
        css = BEST_ROW if label == best else ""
        if label == chosen:
            css += "; font-weight: bold"
        return [css] * len(row)

    return (
        shown.rename(columns=NAMES)
        .style.apply(style, axis=1)
        .format(precision=4)
        .hide(axis="index")
        .set_caption(caption)
    )


def axis_table(frame, axes, score="S_pooled", caption="", missing=None):
    """Best score reachable with every value of every axis (all other axes free)."""
    blocks = []
    for axis in axes:
        best = frame.groupby(axis, dropna=False, observed=True)[score].min().reset_index()
        best[axis] = readable(best[[axis]], missing)[axis].astype(str)
        blocks.append(best.rename(columns={axis: "value"}).assign(setting=NAMES.get(axis, axis)))
    shown = pd.concat(blocks).set_index(["setting", "value"])[[score]]
    shown.columns = [f"best {NAMES.get(score, score)}"]
    starts = np.cumsum([0] + [frame[axis].nunique(dropna=False) for axis in axes[:-1]])
    rules = [
        {
            "selector": f"tbody tr:nth-child({start + 1}) th, tbody tr:nth-child({start + 1}) td",
            "props": "border-top: 2px solid #52514e",
        }
        for start in starts[1:]
    ]
    return shown.style.format(precision=4).set_table_styles(rules).set_caption(caption)


def acceptance_table(comparisons: dict, names: dict) -> pd.DataFrame:
    """The three acceptance tests (section 8) for each compared configuration."""
    rows = {
        names.get(label, label): {
            "change in CV score": values["delta_S_pooled"],
            "folds not worse (of 5)": values["folds_not_worse"],
            "change in CV score without P2": values["delta_S_pooled_without_P2"],
            "accepted": "yes" if values["accepted"] else "no",
        }
        for label, values in comparisons.items()
    }
    return pd.DataFrame(rows).T.rename_axis("configuration")


def short(cell_type: str) -> str:
    return cell_type.replace("_cells", "").replace("_", " ")


def composition_plot(composition: pd.DataFrame, title: str, xlabel: str) -> None:
    """One stacked bar per sample: the fraction of each cell type."""
    _, ax = plt.subplots(figsize=(7, 0.35 * len(composition) + 1.2))
    left = np.zeros(len(composition))
    for cell_type, colour in zip(CELL_TYPES, PALETTE):
        ax.barh(
            composition.index,
            composition[cell_type],
            left=left,
            color=colour,
            label=short(cell_type),
            edgecolor="white",
            linewidth=1,
        )
        left += composition[cell_type].to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.25), loc="upper center", frameon=False)
    ax.grid(False)
    plt.show()


PALETTE = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED, GREY]

# %% [markdown]
# ## 1. The data and how we validate
#
# The training data are 21,198 annotated cells from 6 tissue samples (s1–s4, s7, s8) of 5
# patients (P1–P4 and P7; P7 contributes s7 and s8), and 12 bulk samples with known proportions
# (two replicate bulks per tissue sample). The test data are 4 samples from 3 new patients
# (s5, s6, and s9 + s10).

# %%
train_counts = pd.read_csv(DATA / "train_cell_counts.csv", index_col="sample")
true_composition = train_counts[CELL_TYPES].div(train_counts[CELL_TYPES].sum(axis=1), axis=0)
display(
    train_counts.assign(total=train_counts[CELL_TYPES].sum(axis=1))
    .rename(columns=short)
    .style.set_caption("Number of training cells of each type, per sample")
)
composition_plot(
    true_composition, "Training samples differ strongly in composition", "fraction of cells"
)

# %% [markdown]
# The samples differ strongly in composition (s3 is 34 % Fibroblasts, s2 is 18 % Mast cells),
# and every test patient is new. We therefore validate by **leave-one-patient-out
# cross-validation (CV)**: there are 5 *folds*, one per training patient. In each fold, the
# models are fit on four patients and predict the fifth, the *held-out* patient. Every training
# cell and bulk is thus predicted exactly once by a model that never saw its patient; these are
# the **out-of-fold predictions**. Both tasks use the same folds, and the held-out patient's
# predicted cells feed its own deconvolution, as they do at test time. A random split of cells
# would put cells of the same patient on both sides and overestimate the score.
#
# A few exploratory checks before any modelling decided the architecture. Here a **signature**
# is a genes × cell types matrix with the mean expression of each type, and deconvolution
# writes a bulk as a non-negative combination of its columns:
#
# | Observation | Consequence |
# |---|---|
# | Every training bulk proportion is an exact fraction of a cell count (677–1101 cells) | bulks are mixtures of whole cells, so the signature must hold mean counts per cell |
# | Single-cell and bulk counts of the same gene differ by a gene-specific factor (SD of the log-ratio ≈ 0.75, stable across samples) | learn a per-gene single-cell → bulk correction on the training bulks |
# | Predicting each bulk by the true cell composition of its own single-cell sample gives Brier 0.018; deconvolving the bulk alone by non-negative least squares (NNLS) gives 0.131 | the cell annotation drives the deconvolution |
#
# **The CV score.** We rank configurations by the competition score computed on the
# out-of-fold predictions, which we call the **CV score** (`S_pooled` in the saved results):
#
# $$\text{CV score} = \tfrac12\,\frac{\sum_\text{all held-out cells} B}{\sum_\text{all held-out cells} B^0} + \tfrac12\,\frac{\sum_\text{all held-out bulks} B}{\sum_\text{all held-out bulks} B^0}.$$
#
# *Pooled* means that all held-out rows of all five folds go into one sum, instead of
# computing S per fold and averaging the five values. Kaggle does the same over the 20 test
# bulks. Pooling matters here: a fold holds only 2–4 bulks, and P1's bulk reference Brier is
# tiny (0.017 against 0.06–0.15 for the other folds), because P1's composition happens to be
# close to the training mean. Dividing by it gives P1 a bulk term of 1.5 for an ordinary error,
# as the per-fold table below shows. The per-fold mean and SD of S are still reported where
# they help. The **CV cell term** and **CV bulk term** are the two halves of the CV score.

# %%
baseline_folds = folds("2026_11_20_logreg_prior_baseline")
baseline_folds = baseline_folds[baseline_folds["label"] == "hvg2000_C1.0_std1_emnone"]
display(
    baseline_folds.set_index("fold")[["S", "cell_term", "bulk_term", "accuracy"]]
    .rename(columns=NAMES)
    .style.format(precision=4)
    .set_caption("Baseline of section 2, scored per fold: P1's bulk term is inflated")
)

# %% [markdown]
# ## 2. Baseline: logistic regression (sweep `2026_11_20_logreg_prior_baseline`)
#
# **Cells.** A multinomial logistic regression on the expression of the cells:
#
# - **log-CP10k:** each cell's counts are scaled to 10,000 in total and log-transformed,
#   $\log(1 + x)$, which removes differences in sequencing depth between cells;
# - **HVGs (highly variable genes):** only the 1000, 2000 or 4000 genes whose expression varies
#   most across cells are used as input, or all ~ 18,000 genes. They are ranked within every
#   training sample and then combined (scanpy's `seurat` method), which favours genes that are
#   variable in many samples over genes driven by one sample;
# - **standardised:** each gene is optionally scaled to mean 0 and SD 1 over the training cells;
# - **C:** the inverse strength of the L2 penalty on the coefficients. A small C shrinks them
#   strongly; C = 1 is the weakest penalty in the grid.
#
# **Temperature scaling.** A classifier's probabilities are often over- or under-confident, and
# the Brier score punishes both. We therefore rescale them with one number $T$, the
# *temperature*:
#
# $$p_k^{(T)} = \frac{p_k^{1/T}}{\sum_j p_j^{1/T}}.$$
#
# $T > 1$ makes the distribution flatter, $T < 1$ sharper, and $T \to 0$ puts all mass on the
# most likely type. $T$ is fit on the out-of-fold predictions by minimising the Brier score.
# Every model in this notebook is calibrated this way; it never changes which type is most
# likely.
#
# **Bulk.** Each bulk is predicted as the mean predicted cell distribution of its single-cell
# sample.
#
# **Grid.** HVGs {1000, 2000, 4000, all} × C {0.01, 0.05, 0.2, 1} × standardised {yes, no}:
# 32 configurations. We also tried an EM prior shift (Saerens et al. 2002), which re-estimates
# the class frequencies of the held-out sample and adjusts the probabilities to them, before or
# after the temperature. It made the score worse in every configuration, so its 64
# configurations (96 in the full sweep) are not shown.

# %%
baseline = sweep("2026_11_20_logreg_prior_baseline")
baseline = baseline[baseline["prior_shift"] == "none"]
BASELINE = "hvg2000_C1.0_std1_emnone"
display(
    table(
        baseline,
        ["n_hvg", "C", "standardise", *SCORES, "accuracy_mean"],
        BASELINE,
        caption="Top 10 of 32 logistic-regression configurations",
    )
)
display(
    axis_table(
        baseline,
        ["n_hvg", "C", "standardise"],
        caption="Best CV score reachable with each value of a setting",
    )
)

# %% [markdown]
# **Decision:** 2000 HVGs, C = 1, standardised genes, CV score **0.137**.
#
# - The settings barely matter: the top configurations lie within 0.137–0.141, less than the
#   fold-to-fold spread, so we took the best one.
# - The temperature fit on all folds is not optimistic: fit on four folds and applied to the
#   fifth, the CV score is 0.1353 against 0.1366.
# - **The CV bulk term (0.156) is larger than the CV cell term (0.118).** Improving the bulk
#   model is the next step.
#
# A **confusion matrix** shows, for each true type (row), which type the model predicted as
# most likely (column). Numbers are cell counts; the colour is the fraction of the row.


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
    names = [short(c) for c in CELL_TYPES]
    ax.set_xticks(range(9), names, rotation=45, ha="right")
    ax.set_yticks(range(9), names)
    ax.set_xlabel("predicted (most likely type)")
    ax.set_ylabel("true")
    ax.set_title(title)
    ax.grid(False)
    plt.show()


confusion_plot("baseline", "Baseline, out of fold (cell counts; colour = row fraction)")

# %% [markdown]
# The main errors are NK → T (303 of 1274 NK cells), T → NK, and Myofibroblast → T (110 of 343).
# A T ↔ Myofibroblast confusion is biologically odd. We come back to it in section 4.

# %% [markdown]
# ## 3. Bulk deconvolution: W-CLS (sweep `2026_11_20_wcls_deconvolution`)
#
# **The model.** A bulk with gene counts $y$ is written as a mixture of cell-type profiles. The
# *signature* $S$ (genes × 9 types) holds the mean counts per cell of every type, $p$ are the
# unknown proportions and $c$ the unknown number of cells (the scale of the bulk):
#
# $$\min_{p,\,c}\ \|W(y - c\,S p)\|^2 + \lambda c^2 \|p - p_0\|^2 \quad \text{s.t. } p \ge 0,\ \textstyle\sum p = 1.$$
#
# With $\lambda = 0$ this is **weighted constrained least squares (W-CLS)**, a standard
# deconvolution method (see the deconvolution review in NAR 2024): least squares with a weight
# per gene (the diagonal matrix $W$), proportions constrained to be non-negative and to sum to
# one. With $q = c\,p$ it is a non-negative least-squares problem. The settings:
#
# - **signature from:** *pooled*, the mean over all training cells of a type, or *own sample*,
#   the mean over the cells of the bulk's own single-cell sample. For the own-sample signature
#   the cells' types are not known at test time, so each cell contributes to every type in
#   proportion to its predicted probabilities (formula in section 6);
# - **single-cell → bulk correction** (always on): each gene's signature row is multiplied by a
#   factor learned on the training bulks, the median over the training bulks of
#   (observed + 1) / (expected + 1), where *expected* is the signature times the true
#   proportions;
# - **marker genes per type:** only the top-k genes of each type are used, ranked by a Wilcoxon
#   rank-sum test of that type against all others, with k ∈ {10, 25, 50, 100, 200, all genes};
# - **exclusive markers:** optionally, only markers that are at least 2× or 4× (fold change)
#   higher in their type than in any other type;
# - **gene weights W:** none; *Poisson*, $1/\sqrt{\text{expected count}}$, since the SD of a
#   count grows with the square root of its mean; or *inverse variance*,
#   $1/\sqrt{\text{variance}}$ of the gene's relative residual across the training bulks, which
#   down-weights genes the model fits poorly;
# - **λ** ∈ {0, 0.001, 0.01, 0.1, 1, 10}: the strength of a penalty pulling $p$ towards $p_0$,
#   the mean predicted cell distribution of the bulk's single-cell sample (the bulk prediction of
#   section 2).
#
# The cell predictions are fixed to the baseline of section 2; 576 configurations. The table
# also reports the **condition number** of the signature, the ratio of its largest to smallest
# singular value. A large value means some type profiles are nearly collinear, so that small
# changes in $y$ can move the estimate a lot.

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
        caption="Top 10 of 576 deconvolution configurations",
    )
)
display(
    axis_table(
        wcls,
        ["signature_source", "weighting", "lam", "n_markers", "fold_change"],
        "bulk_term_pooled",
        caption="Best CV bulk term reachable with each value of a setting",
    )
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
        label=f"{VALUES['signature_source'][source]} signature",
    )
axs[0].set_xscale("log")
axs[0].set_xlabel("λ (+1e-4 so that λ = 0 is shown)")
axs[0].set_ylabel("CV bulk term")
axs[0].set_title("All genes, inverse-variance weights")
axs[0].legend(frameon=False)

own = wcls[
    (wcls["signature_source"] == "own_sample")
    & (wcls["lam"] == 0)
    & (wcls["weighting"] == "inverse_variance")
]
for fc, colour, name in [
    (np.nan, BLUE, "all markers"),
    (2.0, AQUA, "exclusive, fold change ≥ 2"),
    (4.0, VIOLET, "exclusive, fold change ≥ 4"),
]:
    part = own[own["fold_change"].isna()] if np.isnan(fc) else own[own["fold_change"] == fc]
    axs[1].scatter(
        part["condition_number_mean"], part["bulk_term_pooled"], color=colour, s=22, label=name
    )
axs[1].set_xlabel("condition number of the signature")
axs[1].set_title("Own-sample signature: better conditioning ≠ better estimates")
axs[1].legend(frameon=False, fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Decision:** own-sample signature, all genes, inverse-variance weights, λ = 0. The CV bulk
# term drops from 0.156 to **0.025** and the CV score from 0.137 to **0.071**.
#
# - **The own-sample signature is the decisive choice** (best CV bulk term 0.025 against 0.112
#   pooled). Each bulk is a mixture of cells from its own tissue sample, so that sample's cells
#   describe it far better than a reference pooled over other patients.
# - **Exclusive markers lower the condition number (55 → 11–14) but give worse estimates.**
#   NK/T and Myofibroblast/Fibroblast have no exclusive markers, and discarding genes costs more
#   than the collinearity does.
# - **Almost no pull towards $p_0$ is needed** (λ ≤ 0.001), because the own-sample signature
#   already carries the predicted composition. The neighbouring configurations score 0.025–0.031,
#   so the choice out of 576 configurations on 12 bulks is not luck.
#
# Now the CV cell term (0.118) is five times the CV bulk term, so the next step is the
# annotation.

# %% [markdown]
# ## 4. Better annotation: scANVI and blending (sweeps `2026_11_20_scanvi_ensemble`, `2026_11_20_blend_smoothing`)
#
# **What the errors were.** 271 of the 343 training cells labelled "Myofibroblast" look like T
# cells (they express the T-cell genes CD3D, IL7R, PTPRC) but strongly express the
# *dissociation-stress program*, genes switched on when tissue is broken up into single cells
# (FOS in 96 % of them against 51 % of T cells; JUN, EGR1, HSPA1A/B; van den Brink et al.
# 2017). Only 72 are stromal cells. A common preprocessing step regresses the stress genes out;
# we keep them, because that would erase the signal that defines this label. The NK ↔ T errors
# are cells that express both T-cell (CD3D) and NK genes (NKG7, GNLY), i.e. cytotoxic, NKT-like
# cells, and are largely intrinsic to the data.
#
# **Models.** From here on, every model is scored end to end: its out-of-fold cell
# probabilities give the cell term and also feed the W-CLS deconvolution of section 3.
#
# - **scANVI** (scvi-tools). scVI is a variational autoencoder for raw counts: it compresses
#   every cell into a low-dimensional *latent* vector (10 or 30 dimensions here), with the
#   sample as *batch key*, so that differences between samples are modelled separately and
#   removed from the latent vector. scANVI then adds a cell-type classifier on that latent space
#   and trains it *semi-supervised*: on the labelled training cells together with unlabelled
#   cells, the cells to be predicted (the held-out patient in CV, the test cells in the final
#   fit). Input: raw counts of 2000 or 4000 HVGs. Training uses fixed random seeds and
#   deterministic GPU kernels, so a run is exactly reproducible.
# - **Blend.** A weighted average of the temperature-scaled probabilities of scANVI and the
#   logistic regression of section 2, $p = w\,p_\text{scANVI} + (1 - w)\,p_\text{log. regr.}$,
#   followed by a new temperature, since an average of two models is under-confident.
# - **kNN and smoothing** (second sweep). Harmony (Korsunsky et al. 2019) aligns the principal
#   components of all samples into one embedding; a *kNN classifier* then predicts each cell
#   from the labels of its 30 nearest training cells in that embedding and enters the blend as a
#   third model. *Smoothing* replaces each cell's probabilities by
#   $(1 - \alpha)\,p_i + \alpha\,\bar p_{\text{k nearest held-out cells}}$ (k = 0: no
#   smoothing).

# %%
ensemble = sweep("2026_11_20_scanvi_ensemble")
SCANVI_BLEND = "scanvi_hvg2000_lat30_w0.6"
no_scanvi = {"n_hvg": "no scANVI", "n_latent": "no scANVI"}
display(
    table(
        ensemble,
        ["n_hvg", "n_latent", "scanvi_weight", *SCORES],
        SCANVI_BLEND,
        n=8,
        caption="Top 8 of 41 blends (w = 1: scANVI alone; w = 0: logistic regression alone)",
        missing=no_scanvi,
    )
)
display(
    axis_table(
        ensemble,
        ["n_hvg", "n_latent", "scanvi_weight"],
        caption="Best CV score reachable with each value of a setting",
        missing=no_scanvi,
    )
)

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
        label=f"{hvg} HVGs, {latent} latent dimensions",
    )
logreg_only = ensemble.loc[ensemble["label"] == "logreg_only", "S_pooled"].iloc[0]
ax.axhline(logreg_only, color=GREY, linestyle="--", linewidth=1)
ax.text(0.12, logreg_only + 0.001, "logistic regression alone", fontsize=7, color="#52514e")
ax.set_xlabel("scANVI weight w in the blend (1 = scANVI alone)")
ax.set_ylabel("CV score")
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
        caption="Top 6 of 25 three-model blends with smoothing",
    )
)

# %% [markdown]
# **Decision:** w = 0.6, i.e. 0.6 scANVI (2000 HVGs, 30 latent dimensions) + 0.4 logistic
# regression, CV score **0.0508**.
#
# - scANVI alone (0.058) beats the logistic regression (0.071), but it is sensitive to its
#   settings: 4000 HVGs give 0.071–0.088.
# - The blend halves the CV bulk term (0.027 → 0.013): the bulk term is sensitive to how
#   confident the cell probabilities entering the own-sample signature are, and the blend's are
#   better calibrated.
# - The best kNN + smoothing variant scores 0.0503, a 0.0005 gain found among 25 more
#   configurations with two more components. That is within selection noise (the best of many
#   noisy scores is optimistic), so we kept the simpler two-model blend.

# %%
confusion_plot("scanvi_blend", "0.6 scANVI + 0.4 logistic regression, out of fold")

# %% [markdown]
# ## 5. Averaging scANVI seeds (sweep `2026_11_20_scanvi_seeds`)
#
# A neural network's result depends on its random *seed*, which fixes the initial weights and
# the order of the training batches. Single scANVI seeds with identical settings scored CV
# scores between 0.055 and 0.066 at almost the same accuracy (0.959–0.961). The difference is
# in the shape and calibration of the probabilities, which both the Brier score and the
# own-sample signature are sensitive to. Averaging the probabilities of n seeds should reduce
# this variance. For n = 1–5 (seeds 0 to n − 1), the blend weight w was re-swept.

# %%
seeds = sweep("2026_11_20_scanvi_seeds")
SEEDS = "seeds5_w0.8"
best_seeds = seeds.loc[seeds.groupby("n_seeds")["S_pooled"].idxmin()]
display(
    table(
        best_seeds.sort_values("S_pooled"),
        ["n_seeds", "scanvi_weight", *SCORES],
        SEEDS,
        n=None,
        caption="Best blend weight w for each number of averaged seeds",
    )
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
ax.set_xlabel("scANVI weight w in the blend")
ax.set_ylabel("CV score")
ax.set_ylim(0.045, 0.075)
ax.legend(frameon=False, fontsize=7, ncol=5)
ax.set_title("More seeds: lower score and a larger optimal scANVI weight")
plt.show()

# %% [markdown]
# **Decision:** average 5 seeds, scANVI weight w = 0.8, CV score **0.0485**. 4 seeds scored
# 0.0003 better, but that is noise, and more seeds is the variance-reducing choice. The
# optimal w grows with the number of seeds because the average of several scANVI runs is more
# reliable than one. Section 10 revisits this with 15 seeds.

# %% [markdown]
# ## 6. Sharpness of the signature weights (sweep `2026_11_20_signature_sharpness`): no change
#
# **How the own-sample signature uses the cell probabilities.** Let $x_{ig}$ be the count of
# gene $g$ in cell $i$ of a sample and $p_{ik}$ the predicted probability that cell $i$ is of
# type $k$. The own-sample signature is the probability-weighted mean counts per cell:
#
# $$S_{gk} = \frac{\sum_i w_{ik}\,x_{ig}}{\sum_i w_{ik}}, \qquad w_{ik} = p_{ik}^{(T)}.$$
#
# Until now the weights were the calibrated probabilities, $w_{ik} = p_{ik}$. Here a *second*
# temperature $T$ (same formula as in section 2) is applied to the weights only; the cell
# predictions that are scored stay unchanged. $T = 1$ keeps the calibrated probabilities,
# $T < 1$ sharpens them (each cell counts mostly towards its most likely type), and $T = 0$
# uses hard labels ($w_{ik} = 1$ for the most likely type, 0 otherwise). $T > 1$ softens them.
# Tested on three sources of cell probabilities from the 1-seed models of section 4, with
# T ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2} and λ ∈ {0, 0.001, 0.01}.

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
        label=VALUES["cells"][cells],
    )
ax.set_yscale("log")
ax.set_xlabel("temperature T of the signature weights (1 = calibrated probabilities)")
ax.set_ylabel("CV bulk term (log scale)")
ax.legend(frameon=False)
ax.set_title("For the blend, the calibrated probabilities are already the best weights")
plt.show()
pivot = sharpness[sharpness["lam"] == 0].pivot_table(
    index="signature_temperature", columns="cells", values="bulk_term_pooled"
)
display(
    pivot.rename(columns=VALUES["cells"])
    .rename_axis(index="signature temperature T", columns="cell probabilities from")
    .style.format(precision=4)
    .highlight_min(axis=0, props=BEST_ROW)
    .set_caption("CV bulk term (λ = 0); green: best T for each source")
)

# %% [markdown]
# The best T depends on how confident the input already is: about 0.5 for the logistic
# regression, 0.75 for scANVI and 1 for the blend. Softer weights blur the type profiles until
# they become collinear. For the blend, which is what we use, T = 1 is best, so **nothing
# changes**.

# %% [markdown]
# ## 7. A specialist for T cells, NK cells and Myofibroblasts (sweep `2026_11_20_group_specialist`): kept
#
# **The problem.** Most remaining errors are between three types, which we call the *group*
# G = {T cells, NK cells, Myofibroblasts} (sections 2 and 4: NKT-like cells, and stressed T-like
# cells labelled Myofibroblasts).
#
# **The specialist.** A second logistic regression trained only on the training cells whose
# true label is in G, and only to tell these three types apart. Its input genes are the top 50
# or 100 genes of each type of G, ranked by a Wilcoxon test *within G* (e.g. NK against T and
# Myofibroblast cells, not against all cells), optionally plus *module scores*: the mean
# expression of short curated gene lists (stress, cytotoxic, T-cell, NK-receptor and stromal
# genes). For every cell it gives probabilities $q$ over the three types of G.
#
# **Combining it with the base blend.** The *base blend* is the current best cell model, the
# 5-seed blend of section 5 (0.8 scANVI + 0.2 logistic regression). For each cell, its total
# probability on the group, $p[G].\text{sum}()$, is kept, and only the split of that mass
# between T, NK and Myofibroblasts changes. A fraction $\beta$ of the split comes from the
# specialist, the rest from the base blend:
#
# $$p_\text{new}[G] = p[G].\text{sum}() \cdot \big((1-\beta)\,p[G]/p[G].\text{sum}() + \beta\, q\big).$$
#
# $\beta = 0$ is the base blend, $\beta = 1$ the specialist alone inside the group. The
# probabilities of the other six types are unchanged, and a new temperature is fit afterwards.
# Settings: group (G, or G plus Fibroblasts), genes per type {50, 100}, module scores
# {yes, no} and β ∈ {0, 0.1, 0.25, 0.4, 0.55}.

# %%
specialist = sweep("2026_11_20_group_specialist")
SPECIALIST = "lym_g50_mod0_beta0.25"
display(
    table(
        specialist,
        ["group", "n_genes_per_type", "use_modules", "beta", *SCORES],
        SPECIALIST,
        n=8,
        caption="Top 8 of 33 specialist configurations",
    )
)
display(
    axis_table(
        specialist,
        ["group", "n_genes_per_type", "use_modules", "beta"],
        caption="Best CV score reachable with each value of a setting",
    )
)

base_score = seeds.loc[seeds["label"] == SEEDS, "S_pooled"].iloc[0]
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
        label=f"{genes} genes per type{', module scores' if modules else ''}",
    )
ax.axhline(base_score, color=GREY, linestyle="--", linewidth=1)
ax.text(0.3, base_score + 0.0002, "base blend (β = 0)", fontsize=7, color="#52514e")
ax.set_xlabel("β (share of the specialist in the split within G)")
ax.set_ylabel("CV score")
ax.legend(frameon=False, fontsize=7)
ax.set_title("A small β helps; a large β is worse than the base blend")
plt.show()

# %% [markdown]
# **Decision:** group G = {T, NK, Myofibroblasts}, 50 genes per type, no module scores,
# β = 0.25: CV score 0.0485 → **0.0475**.
#
# - Every variant with β ≤ 0.25 scores 0.0475–0.0479, so the gain is robust, and 4 of 5 folds
#   improve.
# - The gain is small because the stressed "Myofibroblasts" are only ~ 2 % of the T-like cells.
#   A stress score separates them from T cells within each sample with AUC 0.94–0.998, but at
#   2 % prevalence even that leaves many false positives.
# - Module scores and adding Fibroblasts to the group add nothing, so we use the simpler
#   variant.

# %% [markdown]
# ## 8. A stricter rule for adopting changes
#
# From here on the gains were small, so a change is adopted only if it passes three tests
# against the current best (the 5-seed blend with the specialist, CV score 0.0475):
#
# 1. the CV score improves;
# 2. at least 3 of the 5 folds do not get worse (S per fold);
# 3. the CV score computed without the P2 fold improves too.
#
# P2 has by far the worst cell term. Its sample is a stress outlier: 42 % of its T-like cells
# have a high stress score, against at most 21 % in the other training samples and 6–13 % in
# the test samples. A change that only helps P2 says little about the test patients.

# %%
current = folds("2026_11_21_scanvi_15_seeds")
current = current[current["label"] == "seeds5_w0.8_beta0.25"].set_index("fold")
fig, ax = plt.subplots(figsize=(6, 2.4))
x = np.arange(len(FOLDS))
ax.bar(x - 0.18, current.loc[FOLDS, "cell_term"], width=0.34, color=BLUE, label="cell term")
ax.bar(x + 0.18, current.loc[FOLDS, "bulk_term"], width=0.34, color=ORANGE, label="bulk term")
ax.set_xticks(x, FOLDS)
ax.set_ylabel("normalised Brier (per fold)")
ax.legend(frameon=False)
ax.set_title("P2 dominates the cell term (current best, per fold)")
plt.show()

# %% [markdown]
# ## 9. Two ideas that were rejected
#
# ### 9a. Test cells as extra unlabelled scANVI input (sweep `2026_11_21_scanvi_test_pool`)
#
# Recall that scANVI trains on labelled cells together with unlabelled ones, the cells it has to
# predict (section 4). The idea: give it more unlabelled data in every fold by adding the
# Kaggle test cells to the held-out patient. Seeds 0–4 were retrained this way, and the blend
# weight w and the specialist share β (section 7) were re-swept.

# %%
pool = sweep("2026_11_21_scanvi_test_pool")
best_pool = pool.loc[pool.groupby("unlabelled_pool")["S_pooled"].idxmin()]
display(
    table(
        best_pool,
        ["unlabelled_pool", "scanvi_weight", "beta", *SCORES],
        "pool_target_w0.8_beta0.25",
        n=None,
        caption="Best w and β for each unlabelled input (5 seeds, with the specialist)",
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
    ax.set_xticks([0, 1], ["held-out\npatient", "+ test\ncells"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_title(fold)
axs[0].set_ylabel("accuracy of one scANVI seed")
fig.suptitle("Seeds 0–4: adding the test cells hurts P2 and, for 3 seeds, P7", fontsize=9)
plt.tight_layout()
plt.show()
comparison = json.loads((DATA / "acceptance_test_pool.json").read_text())
display(
    acceptance_table(
        {"test": comparison["test_pool_vs_baseline"]},
        {"test": "+ test cells (best w, β) vs. held-out patient only (w 0.8, β 0.25)"},
    )
    .style.format(precision=4)
    .set_caption("Acceptance tests of section 8")
)

# %% [markdown]
# **Rejected:** a CV score of 0.065–0.076 against 0.0475, failing all three tests. With the
# test samples s9/s10 in the unlabelled input, s7's endothelial cells get much more
# Myofibroblast probability (0.09 → 0.29). This blurs the own-sample signature, and P7's bulk
# term jumps from 0.009 to 0.099.
#
# **What this changed in the final fit.** CV only validates scANVI with one patient's cells as
# unlabelled input, whereas the final fit so far used all four test samples at once. We
# therefore added a final-fit variant that fits scANVI **once per test patient** (section 11).
#
# ### 9b. A correction learned on simulated bulks (sweep `2026_11_21_simulated_residual`)
#
# With only 12 training bulks, little can be learned about the remaining bulk error. We
# therefore simulated *pseudobulks*: sums of real training cells of one sample, with
# proportions drawn from a Dirichlet distribution around that sample's composition (its
# concentration, 25–44, fit to the spread of the real replicate pairs), the single-cell → bulk
# gene factor of section 3, and negative-binomial count noise matching the real bulks. On these
# simulations W-CLS reaches a Brier of ≈ 0.0011, against 0.0015 on the real bulks, so the
# simulations are realistic. Two uses were tested:
#
# - **learned correction:** a ridge regression trained on the simulations that corrects the
#   W-CLS proportions;
# - **gene weights from simulated bulks:** the inverse-variance gene weights of section 3,
#   estimated from the residuals on the simulations instead of on the 12 real bulks.

# %%
simulated = sweep("2026_11_21_simulated_residual")
display(
    table(
        simulated,
        ["weights_from", "corrected", *SCORES],
        "weights_real_corr0",
        n=None,
        caption="All four combinations; bold: the current pipeline (real bulks, no correction)",
    )
)
names = {
    "weights_simulation_corr0": "gene weights from simulated bulks",
    "weights_simulation_corr1": "gene weights from simulated bulks + learned correction",
    "weights_real_corr1": "learned correction",
}
display(
    acceptance_table(json.loads((DATA / "acceptance_simulated_residual.json").read_text()), names)
    .style.format(precision=4)
    .set_caption("Acceptance tests of section 8, against the current pipeline")
)

# %% [markdown]
# **Rejected:** all variants stay within 0.0001 of the current pipeline. When the strength of
# the correction was chosen by leaving one sample out, "no correction" won in 4 of 5 folds. The
# simulated gene weights improve the CV score by 0.0001, but only 2 of 5 folds do not get worse.
# The remaining bulk error is specific to each sample (errors of the signature caused by
# annotation errors, deviations of single replicates), which a model that only sees the
# estimate and the composition cannot learn.

# %% [markdown]
# ## 10. Fifteen scANVI seeds (sweep `2026_11_21_scanvi_15_seeds`)
#
# Seeds 5–14 were trained with the same settings. For the average of 5, 10 and 15 seeds, the
# blend weight w and the specialist share β were re-swept.

# %%
fifteen = sweep("2026_11_21_scanvi_15_seeds")
SUBMITTED = "seeds15_w0.8_beta0.25"
best_n = fifteen.loc[fifteen.groupby("n_scanvi_seeds")["S_pooled"].idxmin()]
display(
    table(
        best_n,
        ["n_scanvi_seeds", "scanvi_weight", "beta", *SCORES],
        SUBMITTED,
        n=None,
        caption="Best w and β for each number of averaged seeds",
    )
)
display(
    fifteen[fifteen["beta"] == 0.25]
    .pivot_table(index="scanvi_weight", columns="n_scanvi_seeds", values="S_pooled")
    .rename_axis(index="scANVI weight w", columns="seeds averaged")
    .style.format(precision=4)
    .highlight_min(axis=0, props=BEST_ROW)
    .set_caption("CV score at β = 0.25; green: best w for each number of seeds")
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
ax.set_ylabel("accuracy of one seed")
ax.legend(frameon=False, fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.42))
ax.set_title("P7 is bimodal across seeds; seeds 0–4 were all in the good mode")
plt.show()

per_fold = folds("2026_11_21_scanvi_15_seeds")
per_fold = per_fold[per_fold["label"].isin(["seeds5_w0.8_beta0.25", SUBMITTED])]
per_fold["seeds"] = per_fold["label"].map(
    {"seeds5_w0.8_beta0.25": "5 seeds", SUBMITTED: "15 seeds"}
)
display(
    per_fold.pivot_table(index="fold", columns="seeds", values=["S", "cell_term", "bulk_term"])
    .rename(columns=NAMES, level=0)
    .style.format(precision=4)
    .set_caption("Per-fold scores of 5 and 15 seeds (w 0.8, β 0.25)")
)

# %% [markdown]
# **Result:** 15 seeds score 0.0485, worse than 5 seeds (0.0475), and the whole difference
# comes from P7. Three of the ten new seeds (6, 9 and 12) land in a bad mode on P7, while seeds
# 0–4 all happened to land in the good one. The 5-seed score was a lucky draw, so **0.0485 is
# the honest estimate**. The best w (0.8–0.9) and β (0.25) did not move.
#
# **Decision:** use 15 seeds anyway. On the test set we cannot tell which seeds are in a bad
# mode, and averaging more seeds lowers the variance of the test prediction. This is the one
# change adopted although it fails the acceptance tests of section 8, deliberately and for this
# reason.

# %%
fifteen_names = {
    label: f"{n} seeds, w {w:g}, β {b:g}"
    for label, n, w, b in fifteen[["label", "n_scanvi_seeds", "scanvi_weight", "beta"]].values
}
display(
    acceptance_table(json.loads((DATA / "acceptance_15_seeds.json").read_text()), fifteen_names)
    .head(6)
    .style.format(precision=4)
    .set_caption("Acceptance tests against 5 seeds, w 0.8, β 0.25 (best six candidates)")
)

# %% [markdown]
# ## 11. Final fit and the submission (sweep `2026_11_21_final_fit_protocols`)
#
# All models are refit on all training cells. The temperatures come from the 15-seed
# out-of-fold predictions. scANVI was fit on the test cells in two ways:
#
# - **pooled:** all four test samples as unlabelled input at once;
# - **per patient:** one fit per test patient (s5; s6; s9 + s10), as in cross-validation, where
#   the unlabelled input is always one patient (section 9a).

# %%
protocols = json.loads((DATA / "protocol_comparison.json").read_text())
display(
    pd.DataFrame(
        {
            sample: {
                "same most likely type": values["argmax_agreement"],
                "mean |difference in probability|": values["mean_abs_prob_difference"],
            }
            for sample, values in protocols["per_sample"].items()
        }
    )
    .T.rename_axis("test sample")
    .style.format(precision=4)
    .set_caption("Pooled vs. per-patient scANVI fit on the test cells")
)
print(
    f"mean squared difference of the bulk predictions: {protocols['bulk_mean_squared_difference']:.1e}"
)

# %% [markdown]
# The two variants agree on the most likely type for 99.1 % of the cells, and their bulk
# predictions are practically equal. Only the per-patient file, which mirrors
# cross-validation, was submitted.
#
# The first plot shows the predicted composition of each test sample: the mean predicted
# probability of each cell type over the sample's cells. The two plots below it show the same
# for the training samples, once with the true labels and once with the out-of-fold predictions
# of the submitted pipeline, so the predicted test compositions can be judged against how well
# the pipeline recovers known ones.

# %%
test_composition = pd.read_csv(DATA / "test_predicted_composition.csv", index_col="sample")
composition_plot(
    test_composition.loc[["s5", "s6", "s9", "s10"]],
    "Test samples: predicted composition (submitted file)",
    "mean predicted probability",
)
composition_plot(
    true_composition, "Training samples: true composition (labels)", "fraction of cells"
)
predicted_composition = pd.read_csv(DATA / "train_predicted_composition.csv", index_col="sample")
composition_plot(
    predicted_composition.loc[true_composition.index],
    "Training samples: predicted composition (submitted pipeline, out of fold)",
    "mean predicted probability",
)
display(
    (predicted_composition.loc[true_composition.index] - true_composition)
    .rename(columns=short)
    .style.format("{:+.3f}")
    .background_gradient(cmap="RdBu_r", vmin=-0.05, vmax=0.05, axis=None)
    .set_caption("Predicted minus true fraction, per training sample (out of fold)")
)

# %%
confusion_plot("submitted", "Submitted pipeline, out of fold")

errors = pd.read_csv(DATA / "submitted_bulk_squared_errors.csv", index_col="bulk")
fig, ax = plt.subplots(figsize=(6, 2.4))
mean_error = errors[CELL_TYPES].mean()
ax.bar([short(c) for c in CELL_TYPES], mean_error, color=BLUE)
ax.set_ylabel("mean squared error")
ax.set_title("Remaining bulk error per cell type (out of fold, 12 training bulks)")
plt.xticks(rotation=45, ha="right")
plt.show()

# %% [markdown]
# **Kaggle:** the per-patient submission scored **0.05274** on the public leaderboard (computed
# on all test rows), against a CV score of 0.0485. The gap is small, so the cross-validation
# tracks the leaderboard.
#
# One risk that cross-validation cannot measure remains. About 300 test cells (mostly s9/s10)
# look like *mural cells*, the pericytes and smooth-muscle cells around blood vessels (high
# ACTA2, TAGLN, RGS5; low COL1A1, DCN, LUM). The pipeline calls most of them Myofibroblasts, but
# 19 of the 24 such training cells are labelled Fibroblasts. If the test labels followed that
# convention, these cells alone would cost about +0.02–0.03 in S. The observed gap of +0.004
# suggests that this worst case did not happen.

# %% [markdown]
# ## 12. After the submission: how many genes the specialist needs (sweep `2026_11_23_specialist_genes`)
#
# Recall the *specialist* of section 7: a logistic regression trained only on the training
# cells of the group G = {T cells, NK cells, Myofibroblasts}, whose probabilities $q$ replace a
# share β of the split of each cell's group probability (β = 0.25 in the submission). It used
# the top 50 genes of each type of G, ranked within G, and the default penalty C = 0.1 (C is the
# inverse strength of the L2 penalty, section 2). In the deconvolution (section 3), all genes
# beat a few marker genes, so we asked whether the specialist also gains from more genes.
#
# **Grid (168 configurations), on the submitted 15-seed blend (w = 0.8):**
#
# - **genes:** the top 50, 100, 200, 500 or 1000 genes per type of G; the 2000 HVGs of the
#   base logistic regression (section 2); or all 7,725 genes;
# - **C** ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3}: with thousands of genes and only about 340
#   Myofibroblasts per fold, the model can fit noise, so a stronger penalty (smaller C) may be
#   needed;
# - **β** ∈ {0.1, 0.25, 0.4, 0.55}.
#
# The submitted configuration (50 genes, C = 0.1, β = 0.25) is part of the grid and reproduces
# its CV score of 0.0485.

# %%
genes = sweep("2026_11_23_specialist_genes")
GENE_SETS = ["50", "100", "200", "500", "1000", "hvg", "all"]
genes["genes"] = pd.Categorical(genes["genes"].astype(str), categories=GENE_SETS, ordered=True)
SUBMITTED_SPECIALIST = "g50_C0.1_beta0.25"
REGULARISED = "g50_C0.01_beta0.25"
VALUES["genes"] = {"hvg": "2000 HVGs", "all": "all genes"}
NAMES["genes"] = "genes"
display(
    table(
        genes,
        ["genes", "C", "beta", *SCORES],
        REGULARISED,
        caption="Top 10 of 168 specialist configurations (15 seeds, w 0.8)",
    )
)
display(
    axis_table(
        genes,
        ["genes", "C", "beta"],
        caption="Best CV score reachable with each value of a setting",
    )
)

# %%
fig, axs = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
best_per_genes = genes.groupby("genes", observed=True)["S_pooled"].min()
axs[0].plot(range(len(GENE_SETS)), best_per_genes, marker="o", color=BLUE)
axs[0].set_xticks(range(len(GENE_SETS)), ["50", "100", "200", "500", "1000", "2000\nHVGs", "all"])
axs[0].set_xlabel("genes per type of G")
axs[0].set_ylabel("best CV score (over C and β)")
axs[0].set_title("More genes make the specialist worse")
submitted_score = genes.loc[genes["label"] == SUBMITTED_SPECIALIST, "S_pooled"].iloc[0]
for ax in axs:
    ax.axhline(submitted_score, color=GREY, linestyle="--", linewidth=1)
axs[0].text(3, submitted_score - 0.0002, "submitted", fontsize=7, color="#52514e")

fifty = genes[genes["genes"].astype(str) == "50"]
for beta, colour in zip([0.1, 0.25, 0.4, 0.55], [GREY, BLUE, ORANGE, YELLOW]):
    curve = fifty[fifty["beta"] == beta].sort_values("C")
    axs[1].plot(curve["C"], curve["S_pooled"], marker="o", ms=4, color=colour, label=f"β {beta:g}")
axs[1].set_xscale("log")
axs[1].set_xlabel("C (smaller = stronger penalty)")
axs[1].set_title("50 genes per type: a stronger penalty helps a little")
axs[1].legend(frameon=False, fontsize=7)
plt.tight_layout()
plt.show()

per_fold = folds("2026_11_23_specialist_genes")
per_fold = per_fold[
    per_fold["label"].isin([SUBMITTED_SPECIALIST, REGULARISED, genes["label"].iloc[0]])
]
per_fold["configuration"] = per_fold["label"].map(
    {
        SUBMITTED_SPECIALIST: "submitted (C 0.1, β 0.25)",
        REGULARISED: "chosen (C 0.01, β 0.25)",
        genes["label"].iloc[0]: "best (C 0.003, β 0.4)",
    }
)
display(
    per_fold.pivot_table(index="fold", columns="configuration", values="S")
    .style.format(precision=4)
    .set_caption("S per fold, 50 genes per type")
)
genes_names = {
    label: f"{VALUES['genes'].get(g, f'{g} genes per type')}, C {c:g}, β {b:g}"
    for label, g, c, b in genes[["label", "genes", "C", "beta"]].values
}
display(
    acceptance_table(
        json.loads((DATA / "acceptance_specialist_genes.json").read_text()), genes_names
    )
    .head(6)
    .style.format(precision=4)
    .set_caption("Acceptance tests (section 8) against the submitted specialist")
)

# %% [markdown]
# **Result: more genes do not help.** From 200 genes per type upwards every configuration is
# worse than the submission, and with 1000 genes, the 2000 HVGs or all genes, all 5 folds get
# worse. Unlike the deconvolution, which fits each bulk with its own sample's cells, the
# specialist must generalise to a new patient from only about 340 Myofibroblasts per fold, and
# thousands of genes let it fit patient-specific noise instead.
#
# **A stronger penalty on the same 50 genes helps a little.** The best configuration
# (C = 0.003, β = 0.4) improves the CV score by 0.0007, but it is the best of 168, so the gain
# is probably optimistic, and it makes P4 worse by 0.0024. We chose **C = 0.01, β = 0.25**
# instead: 0.0485 → **0.0480**, passing all three acceptance tests (4 of 5 folds not worse,
# and an improvement without P2), with β unchanged.
#
# **Not submitted.** Most of the gain comes from the P2 fold, and a change of 0.0005 is
# probably smaller than the noise of the public leaderboard, so the submission was not
# repeated for it.

# %% [markdown]
# ## 13. Summary: the best model of every stage
#
# Every row is the best (or the chosen) configuration of one experiment, scored by the
# competition score on the cross-validation predictions (**CV score**, section 1), sorted
# best first. The fold mean ± SD is S computed per fold and averaged over the 5 folds. Only
# the submitted pipeline has a Kaggle score. Green: the best CV score, and the submitted
# pipeline (bold).
#
# The best CV score belongs to a rejected change, the gene weights from simulated bulks
# (section 9b). Its gain of 0.0001 came with only 2 of 5 folds not getting worse, so it failed
# the acceptance tests of section 8. The submitted 15-seed pipeline scores 0.001 worse than
# the 5-seed pipeline with the specialist for the reason given in section 10: the five seeds
# were a lucky draw. The last stage, the more strongly penalised specialist of section 12, was
# found after the submission; it passed the acceptance tests but was not submitted.

# %%
stages = [
    (
        "2026_11_20_logreg_prior_baseline",
        BASELINE,
        "logistic regression; bulk = mean predicted cell distribution",
        "kept",
    ),
    ("2026_11_20_wcls_deconvolution", WCLS, "+ own-sample W-CLS deconvolution", "kept"),
    ("2026_11_20_scanvi_ensemble", "scanvi_hvg2000_lat30_w1.0", "scANVI alone (1 seed)", "dropped"),
    ("2026_11_20_scanvi_ensemble", SCANVI_BLEND, "0.6 scANVI + 0.4 log. regression", "kept"),
    (
        "2026_11_20_blend_smoothing",
        smoothing["label"].iloc[0],
        "+ kNN and smoothing",
        "rejected",
    ),
    ("2026_11_20_scanvi_seeds", SEEDS, "5 scANVI seeds, w 0.8", "kept"),
    (
        "2026_11_20_signature_sharpness",
        "blend_sigT1_lam0",
        "signature temperature (1-seed blend)",
        "no change",
    ),
    ("2026_11_20_group_specialist", SPECIALIST, "+ T/NK/Myofibroblast specialist, β 0.25", "kept"),
    (
        "2026_11_21_scanvi_test_pool",
        best_pool.sort_values("S_pooled")["label"].iloc[-1],
        "test cells as extra scANVI input",
        "rejected",
    ),
    (
        "2026_11_21_simulated_residual",
        simulated["label"].iloc[0],
        "gene weights from simulated bulks",
        "rejected",
    ),
    ("2026_11_21_scanvi_15_seeds", SUBMITTED, "15 scANVI seeds (submitted)", "submitted"),
    (
        "2026_11_23_specialist_genes",
        REGULARISED,
        "15 seeds, specialist with C 0.01",
        "accepted, not submitted",
    ),
]
rows = []
for name, label, description, status in stages:
    row = sweep(name).set_index("label").loc[label]
    rows.append(
        {
            "stage": description,
            "status": status,
            "CV score": row["S_pooled"],
            "CV cell term": row["cell_term_pooled"],
            "CV bulk term": row["bulk_term_pooled"],
            "fold mean ± SD of S": f"{row['S_mean']:.4f} ± {row['S_std']:.4f}",
            "Kaggle public": "0.05274" if label == SUBMITTED else "not submitted",
        }
    )
summary = pd.DataFrame(rows).sort_values("CV score").reset_index(drop=True)


def summary_style(row):
    css = BEST_ROW if row.name == 0 or row["status"] == "submitted" else ""
    if row["status"] == "submitted":
        css += "; font-weight: bold"
    return [css] * len(row)


display(
    summary.style.apply(summary_style, axis=1)
    .format(precision=4)
    .hide(axis="index")
    .set_caption("Best configuration of every stage, sorted by CV score")
)

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
y = np.arange(len(summary))[::-1]
colours = [ORANGE if status == "submitted" else BLUE for status in summary["status"]]
ax.barh(y, summary["CV score"], color=colours, height=0.6)
for position, value in zip(y, summary["CV score"]):
    ax.text(value + 0.002, position, f"{value:.4f}", va="center", fontsize=7)
ax.set_yticks(y, summary["stage"], fontsize=7)
ax.set_xlabel("CV score: competition score on the out-of-fold predictions (lower is better)")
ax.set_title("From 0.137 to 0.0485 in CV; 0.0527 on Kaggle (submitted pipeline in orange)")
plt.show()

# %% [markdown]
# ## 14. Batch effects
#
# A *batch effect* is a systematic difference in measured expression that comes from how a
# sample was processed (sequencing run, chemistry, dissociation, handling) or from the donor,
# rather than from the cell type. A model can mistake such a difference for biology and fail
# on new samples. There are three kinds in this project, and the pipeline handles each:
#
# 1. **Between samples and patients, within the single-cell data.** Every training sample comes
#    from a different patient and processing, and every test patient is new.
#    - scANVI corrects for it explicitly: the sample is its *batch key* (section 4), so the
#      autoencoder models each sample's shift separately and the classifier works on a latent
#      space with that shift removed.
#    - The logistic regression does not correct for it: its genes are standardised over all
#      training cells together, not per sample. Its HVGs are, however, chosen to be variable in
#      many samples (section 2). The two models err differently, which is one reason the blend
#      beats either alone.
#    - A second explicit correction, Harmony with a kNN classifier (section 4), added nothing
#      on top of scANVI.
#    - Leave-one-patient-out cross-validation (section 1) measures exactly this: every score
#      is computed on a patient the models never saw.
# 2. **Between single-cell and bulk sequencing.** The same gene is measured with a different
#    efficiency by the two protocols (SD of the log-ratio ≈ 0.75, stable across samples). The
#    per-gene single-cell → bulk factor learned on the training bulks (section 3) corrects it.
# 3. **Between a bulk and a reference from other patients.** A signature pooled over other
#    patients carries their batch effects into the deconvolution. The own-sample signature
#    (section 3) avoids this completely: each bulk is deconvolved with the cells of its own
#    tissue sample, which share its patient and processing. This is why it lowered the CV bulk
#    term from 0.112 to 0.025.
