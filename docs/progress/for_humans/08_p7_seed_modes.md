# 08 — Why some scANVI seeds fail on P7

## What flips
- In the bad seeds (6, 9, 12) **P7's endothelial cells are called Myofibroblasts**: 263, 303 and 169 of 332 cells. Nothing else changes.
- s7 looks worse only because it holds 301 of those 332 cells. s8's few endothelial cells flip as well, so this is not a two-batch problem.

## Why
- P7 donates 332 of the 369 labelled endothelial cells. When P7 is held out, scANVI trains on **only 37 endothelial cells** (every other fold has ≈ 350).
- The cluster of 332 unlabelled endothelial cells is placed by the unsupervised part (scVI). Depending on the seed, it lands near the few labelled endothelial cells or near the Myofibroblasts, and scANVI then pulls it the rest of the way. In the worst seed, 66 % of these cells' nearest labelled neighbours are Myofibroblasts (good seeds 7–24 %).
- Training itself is fine: the loss curves, final ELBO and classification loss look the same for every seed.
- **The test fits are not exposed to this:** they see all 369 labelled endothelial cells, and the predicted endothelial share per test patient is identical across all 15 seeds.

## A label-free seed check
- For each seed: how often does its call match the average of the other 14 seeds? On P7 the three bad seeds stand far apart (robust z −9.8, −10.9, −5.5; all others ≥ −1.0). On the other folds the lowest seed is usually the worst one, but only by a little (≤ .008 accuracy).
- The ELBO, entropy and confidence do **not** spot bad seeds.
- Dropping flagged seeds per fold: local S_pooled **0.0485 → 0.0475**. But almost all of that is P7, i.e. the CV artefact above.
- On the test patients the check flags a few seeds for small T/NK shifts only. Dropping them changes ≤ 40 of 12,264 test calls. **Expected Kaggle effect: none.**

## Takeaway
- No change to the submission is needed. 0.0485 stays the honest local reference, and the gap to 0.0475 is explained.
- Optional: keep the check (z < −5) as a cheap guard against a catastrophic seed in future fits.
