# 01 — Baseline: logistic regression + composition prior

Date: 2026-11-20 · Sweep: `sweeps/2026_11_20_logreg_prior_baseline.py` · Commit: 55973ef

## Setup

- **Cells (pipeline A):** multinomial logistic regression on log-CP10k expression of highly variable genes.
  - HVGs are selected in-fold and per sample.
  - Probabilities are temperature-scaled; the temperature is fit on pooled out-of-fold (OOF) predictions to minimise the Brier score.
- **Bulk (pipeline 1):** every bulk replicate is predicted as the mean predicted cell-type distribution of its sc sample.
- **Validation:** 5-fold leave-one-patient-out.
- **Grid (96 configs):**
  - HVGs: {1000, 2000, 4000, all}
  - C: {0.01, 0.05, 0.2, 1}
  - gene standardisation: on / off
  - EM prior shift: none / after temperature / before temperature

## Two changes to the evaluation protocol

1. **Ranking metric: pooled S instead of the mean of per-fold S.**
   - A fold holds only 2–4 bulk samples. Its reference Brier score (predicting the other patients' mean proportions) can be tiny: 0.017 for P1, against 0.06–0.15 for the other folds. Dividing by it gives P1 a bulk term of 1.5 and S = 0.81, although its bulk Brier (0.026) is ordinary.
   - The pooled terms divide the total Brier score over all held-out rows by the total in-fold reference Brier. This is the closer analogue of the Kaggle score, which normalises over all 20 test bulks.
   - The per-fold mean ± SD is still reported.
2. **EM prior shift tested in two positions.** EM is correct on a synthetic check and on s1/s7, but on s2 it inflates the Myofibroblast prior (0.06 true → 0.19 on raw probabilities, 0.39 after temperature softening) through the T-cell ↔ Myofibroblast confusion. Saerens et al. assume calibrated posteriors under the training priors, so we also run EM on the raw probabilities before temperature scaling.

## Results

| | S_pooled | cell term | bulk term | accuracy |
|---|---|---|---|---|
| Best: 2000 HVGs, C = 1, standardised, no EM | **0.1366** | 0.1175 | 0.1558 | 0.943 |
| Median over the 32 no-EM configs | 0.1422 | | | |
| Best with EM before temperature | 0.1510 | | | |
| Best with EM after temperature | 0.3002 | | | |

- **Hyperparameters barely matter.** The top 12 configs lie within 0.137–0.141. The best per axis:
  - HVGs: 1000 → 0.140, 2000 → 0.137, 4000 → 0.137, all → 0.139
  - C: all values within 0.137–0.139
  - standardisation on: 0.137; off: 0.139

  These differences are smaller than the fold-to-fold spread, so picking the top config is mildly optimistic. 2000 HVGs with standardisation is a sensible default.
- **EM prior shift hurts in every configuration** and is dropped for now.
- **The pooled temperature is not optimistic.** With temperatures fit on the other four folds only, S_pooled is 0.1353 (vs 0.1366).
- **The bulk term is as large as the cell term** (0.156 vs 0.118), even with this good annotation. Its floor with perfect labels is about 0.17 × the reference, so improving bulk needs pipelines 2/3, not better annotation alone.
- **Main annotation errors (pooled confusion matrix):**
  - NK → T: 303 of 1274 NK cells
  - T → NK: 307
  - Myofibroblast → T: 110 of 343
  - T → Myofibroblast: 126
  - Myofibroblast → Fibroblast: 56

  The two-way T ↔ Myofibroblast confusion is biologically odd and worth inspecting: possible label noise or doublets.
- **P2 is the hardest patient** (cell term 0.235, macro F1 0.83).

## Output

`logs/sweep_outputs/2026_11_20_logreg_prior_baseline/hvg2000_C1.0_std1_emnone/submission.csv` is the best config refit on all training cells. It has not been submitted.
