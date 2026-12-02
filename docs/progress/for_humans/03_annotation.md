# 03 — Better cell annotation: scANVI, kNN, blending and smoothing

Date: 2026-11-20 · Sweeps: `2026_11_20_scanvi_ensemble.py`, `2026_11_20_blend_smoothing.py`

Every cell model is scored end to end: its out-of-fold probabilities also drive the bulk model from 02 (own-sample W-CLS). The own-sample signature depends on the cell predictions, so better cells also mean better bulk.

## What the errors were

- **"Myofibroblasts" is mostly a stress state.** 271 of the 343 "Myofibroblast" cells look like T cells (CD3D, IL7R, PTPRC) but highly express the dissociation-stress program: FOS in 96 % vs 51 % of T cells, plus JUN, EGR1 and HSPA1A/B (van den Brink et al., 2017). Only 72 are stromal (COL1A1⁺, DCN⁺).
  - Decision: keep the stress genes. Regressing them out, a common preprocessing step, would erase the signal that defines this label.
- **NK ↔ T confusion is mostly intrinsic.** Misclassified cells express both CD3D and NKG7/GNLY, i.e. cytotoxic or NKT-like cells on the boundary.

## Methods

- **B. scANVI.** scVI on raw counts with batch = sample, then scANVI label transfer.
  - Transductive: the held-out patient's cells (or the Kaggle test cells) are unlabelled training input.
  - Deterministic on the GPU: two identical runs give identical predictions.
- **C. Harmony embedding** (PCA of training-fold HVGs, corrected per sample) with:
  - a kNN classifier: label fractions of the 30 nearest training cells;
  - smoothing: averaging any model's probabilities with its k nearest held-out neighbours, with strength α.
- **Blending.** A convex combination of the temperature-scaled models, followed by a new temperature (a linear pool is under-confident).

## Results (S_pooled, 5-fold leave-one-patient-out)

| Cell model | S_pooled | cell term | bulk term |
|---|---|---|---|
| Logistic regression (02) | 0.0712 | 0.118 | 0.025 |
| scANVI, 2000 HVGs, 30 latent dims | 0.0584 | 0.089 | 0.027 |
| **0.6 scANVI + 0.4 logistic regression** | **0.0508** | 0.089 | 0.013 |
| 0.6 scANVI + 0.3 logreg + 0.1 kNN, smoothing k = 5, α = 0.25 | 0.0503 | 0.085 | 0.016 |

- **scANVI is the strongest single model**, but it is sensitive to its settings:
  - With 4000 HVGs it is worse (S 0.071–0.088).
  - One run collapsed on P7 (accuracy 0.93 vs 0.97).
  - Blending with logistic regression removes most of this risk and halves the bulk term.
- **Smoothing helps a weak model a lot but a good blend little.** Cell term: logistic regression 0.118 → 0.101, scANVI 0.089 → 0.087. scANVI's latent space already shares information between neighbours.
- **kNN adds almost nothing on top of scANVI + logistic regression.** The three-model blend gains 0.0005 in S, well within selection noise over 660 configurations.
- **The bulk term varies between 0.013 and 0.022** across blends with nearly identical cell terms. It is sensitive to how soft the cell weights entering the own-sample signature are, which is worth tuning separately.

## Decision

- We prefer the **two-model blend (0.6 scANVI + 0.4 logistic regression)**. It scores the same as the three-model + smoothing variant, has fewer moving parts and fewer selected hyperparameters.
- Both submissions are written (local S ≈ 0.05, below the 0.1 submission threshold):
  - `logs/sweep_outputs/2026_11_20_scanvi_ensemble/scanvi_hvg2000_lat30_w0.6/submission.csv`
  - `logs/sweep_outputs/2026_11_20_blend_smoothing/logreg0.3_scanvi0.6_knn0.1_smooth_k5_a0.25/submission.csv`

## Remaining errors (best blend, pooled)

- NK → T: 288 of 1274.
- Myofibroblasts: 129 of 343 correct, 137 → T, 61 → Fibroblasts.
- P2 is still the hardest patient: cell term 0.168, against 0.05–0.11 for the others.
