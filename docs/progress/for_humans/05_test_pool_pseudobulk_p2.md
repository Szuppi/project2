# 05 — Test cells in scANVI, simulated pseudobulks and the P2 diagnosis

Date: 2026-11-21 · Sweeps: `2026_11_21_scanvi_test_pool.py`, `2026_11_21_simulated_residual.py` · Diagnosis scripts: `docs/progress/for_agents/scripts/2026_11_21_p2_diag*.py`

## New rule for adopting a change

Every change must pass three tests against the current best (`codebase/experiments/acceptance.py`):

1. S_pooled improves;
2. at least 3 of 5 folds do not get worse;
3. S_pooled without P2 also improves.

P2 has by far the worst cell term (0.157), and a change that only helps P2 says little about the test patients.

## Kaggle test cells in scANVI's unlabelled pool: rejected

- **Is it allowed?** Yes. The test cells enter without labels, as in the final fit, and nothing about the held-out patient's labels reaches training.
- **Does it help?** No. It gave S_pooled 0.065–0.076 against 0.0475 for the held-out patient alone, and it failed all three conditions of the rule.
- **Why.** With s9/s10 in the pool, s7's endothelial cells get much more Myofibroblast probability (0.09 → 0.29). This blurs the own-sample signature, and P7's bulk term jumps from 0.009 to 0.099.
- **Consequence.** CV only validates "one patient unlabelled at a time". The final fit currently pools all four test samples. Fitting once per test patient would mirror the validated procedure (open question).

## Pipeline 3, a correction learned on simulated pseudobulks: rejected

- **Simulator.** Pseudobulks are mixtures of real cells of each training sample. Their proportions deviate from the sample composition as much as the real replicates do (Dirichlet α 25–44), with the gene bias and negative-binomial noise taken from the real bulks. On these simulations, W-CLS reaches Brier ≈ 0.0011, against 0.0015 on the real bulks, so the simulations are realistic.
- **(A) Ridge correction of W-CLS.** Leaving one sample out picks "no correction" in 4 of 5 folds. S_pooled goes from 0.0475 to 0.0476.
- **(C) Gene weights from simulated residuals.** S_pooled improves to 0.0474, but only 2 folds don't get worse (P3 gains, P2 and P4 lose), so it is rejected.
- **Why nothing to gain.** The remaining bulk error is sample-specific: annotation-driven signature error and replicate deviations. A model that only sees the estimate and the composition cannot learn it. Deferred alternatives: a direct Scaden-style learner and gradient boosting (see the agent log).

## Why P2 is hard, and what transfers to the test set

- **P2 is a stress outlier.** 42 % of its T-like cells have a high immediate-early-gene (stress) score, against at most 21 % in other samples. The T-like "Myofibroblast" label only occurs in that stressed tail, so P2 has 6 % such cells and most of its errors are T ↔ Myofibroblast.
- **No test sample is like that** (6–13 % stressed T-like cells). P2 inflates our local cell term, and its failure mode should matter little on Kaggle. Nothing to fix.
- **s5 is the least confident test sample**, but because of the NK ↔ T confusion every fold shares, not stress.
- **A transferable risk that local CV cannot see: mural cells.**
  - About 300 test cells (mostly s9/s10) look like pericytes or vascular smooth muscle (ACTA2, TAGLN, RGS5 high; COL1A1, DCN, LUM low). The model calls 238 of them Myofibroblasts, with confidence 0.92.
  - Training has only 24 such cells, and 19 of them are labelled **Fibroblasts**.
  - If the test labels follow the training convention, this costs about 0.03 cell Brier (≈ +50 %). If they are labelled Myofibroblasts, we are right.
  - Each CV fold holds at most 12 such cells, so local CV cannot measure this risk.

## Open questions

- **Mural cells:** postponed until we have a Kaggle score. The options are to leave the predictions, to add an out-of-distribution hedge, or to spend two submissions as a probe.
- **Final fit per test patient:** each scANVI fit would see exactly one unlabelled patient, as in CV, instead of all three test patients at once.

## Current best (unchanged)

5-seed scANVI (0.8) + logistic regression (0.2) + specialist (β 0.25), own-sample W-CLS: **S_pooled 0.0475**. Seeds 5–14 are being trained for the 15-seed average.
