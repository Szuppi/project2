# 00 — Plan: validation, features and model pipelines

Date: 2026-11-20

## What the data told us before modelling

Quick exploratory checks (single runs, untuned, leave-one-patient-out over P1–P4, P7):

| Observation | Evidence | Consequence |
|---|---|---|
| Bulk samples are mixtures of whole cells | Every row of `train_bulk_props.csv` is an exact fraction of a cell count between 677 and 1101 | Proportions are cell fractions, so the signature matrix must hold mean counts per cell, not normalised profiles |
| sc and bulk differ by a systematic per-gene bias | Pseudobulk vs bulk of the same sample: log-correlation ≈ 0.91, per-gene log2-ratio SD ≈ 0.75; bias vectors correlate 0.86 across samples | Learn a per-gene sc→bulk correction from the training bulks |
| Bulk-only deconvolution is weak | NNLS: Brier 0.131; weighted NNLS + bias correction: 0.060; mean-proportion reference: 0.105 | Bulk expression alone is not enough |
| The matching sc sample's composition is a strong predictor | True sc composition of the sample → bulk Brier 0.018; composition predicted by a logistic regression → 0.019 | Cell annotation (WP2.1) drives deconvolution (WP2.2) |
| Replicates truly deviate from the sc composition | 0.018 is ~20× the error expected from random ~800-cell subsampling (~0.0008) | Only the bulk expression can recover the replicate-level deviation |
| Annotation is already fairly accurate | Logistic regression on 2000 HVGs: 89–95 % accuracy per held-out patient, normalised cell term 0.09–0.25; main errors NK→T and Myofibroblast→T | Remaining gains: calibration and the hard pairs |

## Decisions

1. **Environment.** Dedicated conda env `ml4g_project2`, exported to `environment.yml`.
2. **Validation.** 5-fold leave-one-patient-out, identical folds for both tasks. P7's two samples and each sample's bulk replicates stay together. The out-of-fold annotations of the held-out patient feed that fold's deconvolution, as at test time. We report mean and SD of the score across folds.
3. **Metric.** The Kaggle score *S* per fold, normalised by that fold's references (training-fold cell frequencies, mean training-fold bulk proportions). We log both halves separately plus accuracy, per-class F1 and the confusion matrix. Neither half is assumed to be the bottleneck in advance.
4. **Transductive use of unlabelled cells.** Allowed: the rules forbid external data about these patients, not using the provided test expression. The unlabelled pool is the cells being predicted (the held-out patient in CV, the Kaggle test cells for the final fit).
5. **Class-prior adaptation.** EM prior-shift correction (Saerens et al., 2002), applied per sample after calibration, as a sweep axis.
6. **Calibration and ensembling.** One temperature per model plus convex ensemble weights, both fit on pooled out-of-fold predictions. Optimism check: temperature fit on four folds, applied to the fifth.
7. **Code layout.**
   - `codebase/features/`: fold-aware preprocessing.
   - `codebase/models/annotation/` and `codebase/models/deconvolution/`: the models.
   - `codebase/experiments/`: folds, metrics, CV runner, calibration, submission.
   - Fitted feature parameters are cached in `logs/experiments/feature_cache/`. Nothing fitted ever sees the held-out fold.
8. **Sweep outputs.** `logs/sweep_outputs/<sweep file name>/` with `sweep.log` and one human-readable folder per config (e.g. `hvg2000_C0.05_std1_em1/`); the scores go to `logs/metrics_scores/<sweep file name>/`, with `summary.csv`.
9. **Submissions.** Made by hand by the team, never from code.

## Model pipelines

Cell-type annotation:

- **A. Logistic regression** on log-CP10k HVGs. The baseline.
- **B. scVI → scANVI**, semi-supervised integration with batch = sample.
- **C. Harmony + Leiden/kNN smoothing** of A's or B's probabilities.

Bulk deconvolution, all built on the prior *p_sc* (the predicted composition of the matching sc sample):

1. **Prior only.** p̂ = p_sc.
2. **Prior-regularised W-CLS.** min ‖W(y − S p)‖² + λ‖p − p_sc‖² with p ≥ 0 and Σp = 1. λ = 0 is plain W-CLS.
   - Sweep axes: λ; markers per type k ∈ {10, 25, 50, 100, 200, all}; marker exclusivity off / on with fold-change threshold {2, 4}; weights {none, Poisson, inverse variance}.
   - Per-gene bias correction is on. The condition number of S is logged.
3. **Learned residual model** trained on pseudobulks simulated around each training sample.
   - The Dirichlet spread is estimated from the real replicates.
   - Simulation applies the gene bias and negative-binomial noise.

## Deferred approaches

- Including the Kaggle test cells in the unlabelled pool of every CV fold. This gives more data for integration, but each fold is costlier and no longer mirrors the final fit exactly.
- Nested CV for the temperature and ensemble weights instead of pooled out-of-fold fitting.

## Order of work

1. Milestone 1: environment, folds, metrics, caching, pipeline A + prior-only bulk + EM + temperature scaling, first sweep.
2. Then W-CLS, then scANVI, then Harmony smoothing, then the simulator and residual model, then the ensemble.
