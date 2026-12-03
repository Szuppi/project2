# 10 — Test-similarity-weighted CV (2026-11-23)

**Question.** The test patients do not resemble all training patients equally. Does weighting the CV folds by that resemblance change any decision?

**Method.** For every test cell, take its 15 nearest training cells (PCA of 2000 HVGs) and count which training patient each comes from. These counts, averaged over all test cells, become the fold weights: P1 0.07, P2 0.09, P3 0.17, P4 0.18, P7 0.49. Every held-out row of a fold is weighted by its fold's weight, and the score is pooled as before. Code: `codebase/experiments/test_similarity.py`, `sweeps/2026_11_23_test_similarity_cv.py`.

**Result.**
- Submitted pipeline: 0.0485 plain → 0.0453 weighted. Development pipeline (C 0.01 specialist): 0.0480 → 0.0449.
- No past decision changes: 9 of 12 sweeps pick the same best configuration, and the other three agree with the choices made.
- The weighted level is not an estimate of the Kaggle score (Kaggle gave 0.0527). It is lower mainly because P2 is down-weighted. Use it only to compare configurations.
- P7 gets half of the weight, so the score exaggerates P7's endothelial artefact. For changes aimed at that, use the plain score.

**Decision.** Report it next to the plain CV score; keep ranking by the plain score.

**Covariates.** The stress score marks the Myofibroblast label and should not be regressed out, but it helps as a specialist feature (cross-fitted check −0.0004). log n_genes and pct_mt add nothing. s7 and s8 behave like two batches, so the batch key stays the sample.
