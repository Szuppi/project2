# 17 — Fourth place and the relative T/NK expert

Date: 2026-12-01 · Sweeps: `2026_12_01_booster_tnk.py`, `2026_12_01_tnk_relative_expert.py`

## The booster split on Kaggle

Submission 6, the booster T/NK split on top of submission 4, scored **0.04941** on Kaggle (submission 4: 0.05176), which was fourth place. Only the split between T and NK cells changed. The T + NK probability of every cell, the other seven types and the 20 bulk rows were kept, so the gain of 0.00235 comes from that split. 59 of the 82 changed most-likely labels were in s5.

Out of fold, the split saved 19.0 Brier units on true T cells and 4.2 on true NK cells. A uniform NK shift of the same size in each sample saved 14.6 on T but lost 15.8 on NK. The booster helped because it moved individual cells, not the NK share of a sample.

## A T/NK expert on relative expression

The expert is a boosted-tree model fit only on the T and NK cells of the training patients. Its genes are the 150 with the most consistent T vs NK difference across the training patients. Every feature enters as its value and as its percentile rank within the cell's sample, among the cells with clear T or NK marker counts. Its split is mixed into the booster split with weight w.

| Cell predictions (bulk rows of submission 4) | CV score | Patients improved |
|---|---:|---:|
| Submission 6 (booster split) | 0.04594 | — |
| Relative tree, w = 0.3 | **0.04503** | 5/5 |
| Relative tree, w chosen on the other patients | 0.04528 | 3/5 |
| Boundary-weighted tree, w chosen on the other patients | 0.04530 | 4/5 |
| 2.35 × the booster change + 45 % of the pericyte change | 0.04580 | 3/5 |

- The fixed weight of 0.3 was chosen on the same five patients, so its CV gain is optimistic.
- A kernel logistic regression on the same features was weaker.
- The last row scales the earlier changes by coefficients fitted to Kaggle scores. It was not submitted.

**Decision.** The relative tree at w = 0.3 became submission 7. It lowers the predicted NK share of s5 by 1.7 percentage points.
