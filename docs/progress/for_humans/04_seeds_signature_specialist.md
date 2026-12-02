# 04 — Seed averaging, signature sharpness and a T/NK/Myofibroblast specialist

Date: 2026-11-20 · Sweeps: `2026_11_20_scanvi_seeds.py`, `2026_11_20_signature_sharpness.py`, `2026_11_20_group_specialist.py`

All scores are S_pooled over 5-fold leave-one-patient-out, end to end (cells → own-sample W-CLS bulk).

## Step 1 — Average scANVI over seeds: kept

- **Single seeds vary a lot.** scANVI with identical settings but seeds 0–4 scores S between 0.0545 and 0.0661, although accuracy barely moves (0.959–0.961). The difference lies in the shape and calibration of the probabilities, which both the Brier score and the own-sample signature are sensitive to.
- **Averaging the raw probabilities of several seeds reduces that variance.** The scANVI cell term falls from 0.089 (1 seed) to 0.082 (5 seeds). The averaged model deserves a larger blend weight (0.8 instead of 0.6).

| scANVI seeds | Best blend weight | S_pooled |
|---|---|---|
| 1 | 0.6 | 0.0508 |
| 3 | 0.7 | 0.0491 |
| 4 | 0.8 | 0.0482 |
| 5 | 0.8 | 0.0485 |

- Decision: **5 seeds, weight 0.8.** 4 seeds scored 0.0003 better, but that is noise, and more seeds is the variance-reducing choice.

## Step 2 — Separate sharpness for the signature weights: rejected

- The own-sample signature weights each cell by its predicted probabilities. We tried tempering these weights separately (0 = hard labels, < 1 sharper, > 1 softer).
- **The calibrated probabilities of the blend were already best** (bulk term 0.0129). Sharper weights lost a little, hard labels more (0.024).
- **Softer weights break the deconvolution** (0.12–0.52): the type profiles blur together and become collinear.
- **The optimum depends on how confident the input already is:** about 0.5 for logistic regression, 0.75 for scANVI and 1 for the blend. No change to the pipeline.

## Step 3 — Specialist for T / NK / Myofibroblasts: kept (small gain)

- **Idea.** The base blend decides how much probability goes to the confusable group. A specialist trained only on that group's training cells (logistic regression on genes ranked within the group) redistributes it: new = (1 − β) · base + β · specialist, within the group.
- **Why the gain is small.** Within each sample, a stress-gene score separates the T-like "Myofibroblasts" from T cells almost perfectly (AUC 0.94–0.998). But they are only ~2 % of T-like cells, so even a good score gives many false positives, most of them in s2.
- **Results.**
  - Base 0.0485 → **0.0475** at β = 0.25 with 50 genes per type.
  - Every variant with β ≤ 0.25 scores 0.0475–0.0479, so the gain is robust. Larger β hurts: the specialist alone is less accurate than the base.
  - Curated module scores (stress, cytotoxic, T-cell, NK, stromal) add nothing on top of the genes, so the simpler variant without them is used.
  - Adding Fibroblasts to the group does not help.
  - 4 of 5 folds improve (P2 is slightly worse).
  - Confusions shrink slightly: Myofibroblast → T 128 → 121, T → NK 171 → 159.

## Current best

| | S_pooled | cell term | bulk term | fold S |
|---|---|---|---|---|
| 5-seed scANVI (0.8) + logistic regression (0.2) + specialist (β 0.25) | **0.0475** | 0.080 | 0.015 | 0.054 ± 0.019 |

Submission (not submitted): `logs/sweep_outputs/2026_11_20_group_specialist/lym_g50_mod0_beta0.25/submission.csv`
