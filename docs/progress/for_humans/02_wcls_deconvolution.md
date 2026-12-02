# 02 — Pipeline 2: prior-regularised W-CLS deconvolution

Date: 2026-11-20 · Sweep: `sweeps/2026_11_20_wcls_deconvolution.py`

## Method

For a bulk sample with counts y, signature S (mean counts per cell, genes × 9 types) and prior p0 (the predicted composition of the matching sc sample):

    min ||W (y − c S p)||² + λ c² ||p − p0||²   s.t.  p ≥ 0, Σp = 1, c > 0

- c is the unknown bulk scale (number of cells × sequencing depth).
- With q = c p this becomes a non-negative least-squares problem in q. p = q / Σq then satisfies both constraints exactly.
- λ = 0 is plain W-CLS (Deconvolution of Bulk, NAR 2024); large λ returns the prior.

Ingredients, all fit on the training fold only:

- **Gene bias.** A per-gene bulk/sc factor: the median log ratio of training bulks to their pseudobulk from true proportions.
- **Signature source.**
  - *pooled*: all labelled training cells.
  - *own sample*: the bulk's own sc sample, with cells weighted by their predicted probabilities. This is possible because every bulk comes from a tissue sample whose single cells we have.
- **Markers.** Wilcoxon one-vs-rest on training cells, with k ∈ {10, 25, 50, 100, 200} genes per type or all genes.
  - Exclusivity off: union of the top-k lists.
  - Exclusivity on: a gene is kept only if its own-type mean is ≥ 2× or ≥ 4× the second-highest type mean.
- **Weights W.** None; Poisson, 1/√expected; or inverse variance, 1/√(the variance across training bulks of the gene's residual under the bias-corrected model).

Cell predictions are fixed to the best baseline (01_baseline.md). 576 configurations in total.

## Results

| Bulk model | S_pooled | bulk term | bulk Brier |
|---|---|---|---|
| Prior only (01_baseline) | 0.1366 | 0.156 | 0.0163 |
| Best pooled signature (k = 25, Poisson, λ = 1) | — | 0.112 | 0.0117 |
| **Own-sample signature, all genes, inverse-variance weights, λ = 0** | **0.0712** | **0.025** | **0.0026** |

Best bulk term per axis value:

| Axis | Values → best bulk term |
|---|---|
| Signature | own sample 0.025 · pooled 0.112 |
| Weights | inverse variance 0.025 · Poisson 0.032 · none 0.075 |
| λ | 0 → 0.025 · 0.001 → 0.025 · 0.01 → 0.031 · 0.1 → 0.039 · 1 → 0.071 · 10 → 0.119 |
| Markers (overlapping) | 10 → 0.044 · 25 → 0.032 · 50 → 0.036 · 100 → 0.042 · 200 → 0.043 · all → 0.025 |
| Exclusivity | off 0.025 · FC ≥ 2: 0.048 · FC ≥ 4: 0.061 |

- **The own-sample signature is the decisive choice.** The bulks are mixtures of cells from their own tissue sample, so that sample's cells describe them far better than a reference pooled over other patients.
- **Good conditioning did not mean accuracy.** Exclusive markers lower the condition number of S from 55 (all genes) to 11–14, yet give worse estimates. Discarding genes costs more information than collinearity hurts, especially for NK/T and Myofibroblast/Fibroblast, which lack exclusive markers. This contradicts the usual advice that W-CLS needs mutually exclusive markers.
- **Little regularisation is needed** (λ ≤ 0.001). The own-sample signature already carries the predicted composition.
- **The result is robust to the exact settings.** The neighbours of the best config score 0.025–0.031, so picking it from 576 configs on 12 bulks is not just luck.
- **Per fold:**

  | Fold | P1 | P2 | P3 | P4 | P7 |
  |---|---|---|---|---|---|
  | Bulk term | 0.094 | 0.052 | 0.020 | 0.009 | 0.017 |
  | S | 0.109 | 0.144 | 0.072 | 0.071 | 0.041 |

- **Remaining bulk error is concentrated in T cells (0.0078) and Myofibroblasts (0.0093)**, the same pair the annotation confuses. With true labels the own-sample signature reaches a bulk Brier of 0.0017 (exploration), so better annotation pays twice.

## Consequence

The cell term (0.117) is now about five times the bulk term and dominates S. The next step is better annotation: scANVI (pipeline B) and neighbourhood smoothing (pipeline C), plus a look at the T ↔ Myofibroblast confusion.

## Output

`logs/sweep_outputs/2026_11_20_wcls_deconvolution/sigown_kall_fcnone_wivar_lam0/submission.csv` is fit on all training data. It has not been submitted.
