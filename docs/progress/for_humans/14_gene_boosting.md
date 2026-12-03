# 14 — Gradient boosting on genes (2026-12-01)

**Goal at the time.** s1 (Kaggle 0.05274) stays selected unless a new submission reaches third place or better (below 0.04621).

**Why this test.** Gradient boosting had only been tried on 50 principal components. On genes it can split on single markers such as GNLY.

**Method.** scikit-learn gradient boosting on the 2000 HVGs, added to the s1 cell blend. Its weight for each held-out patient was chosen on the other four patients. The rule was written before the run: a gain of at least 0.001, the acceptance rule and guards (a) and (b), both as is and with P7's endothelial cells fixed.

| model alone | accuracy | cell Brier |
|---|---|---|
| boosting on 50 principal components (earlier) | 0.942 | 1,888 |
| logistic regression | 0.948 | 1,779 |
| **boosting on 2000 genes** | **0.956** | **1,471** |
| scANVI, 15 seeds | 0.961 | 1,270 |

| added to s1 (CV S 0.04853) | change in S (negative = better) |
|---|---|
| nested weights | +0.00014 |
| nested weights, P7's endothelial cells fixed | +0.00016 |
| best single fixed weight (0.05, not used to decide) | −0.00002 |

**Result.** Boosting works better on genes than on principal components, and it beats the logistic regression on its own. Adding it to the blend does not improve the score. P2 gains and P3 loses at every fixed weight.

**Decision.** Rejected. It failed the rule, so no test predictions were made. LightGBM was not tested because its installation was blocked. Replacing the logistic regression with boosting was not tested either.
