# 16 — Deadline screens on dev

**1 December 2026.** Cell Me Maybe is fifth. File 5 scored 0.05176 on Kaggle. The last recorded third-place score was 0.04621, a gap of 0.00555. The course invitation did not expose the live leaderboard.

The strongest result used the gene booster to adjust the split between T and NK cells. The final T+NK probability from s1 stayed fixed, as did the other cell probabilities and file 5's bulk predictions.

| Screen | CV result |
|---|---|
| Replace logistic regression throughout the cell blend | The replacement share chosen on the other folds worsened s1 by 0.00089 |
| Apply the booster blend only to the T/NK split | File 5 improved from **0.04670 to 0.04594**, with all five patients better |
| Repeat the T/NK adjustment with temperatures fitted on other patients | The gain was 0.00077 against the recalibrated baseline, with all five patients better. The mean absolute NK-share bias increased by 0.00004 |
| Fit a booster on the top T/NK marker genes | Gained 0.00034 and increased the NK-share bias |
| Use matched bulk expression to choose a T/NK offset | Worsened by 0.00864 at the chosen offset and 0.00249 at half the offset |
| Model correlated bulk residuals or within-type cell variation | Neither improved on file 5 |
| Fit per-gene bias and per-bulk depth jointly | Median polish gained 0.00013 pooled, with gains in three folds and a net loss across fold scores |

The T/NK follow-up was chosen after seeing the replacement results on the same five patients. Its CV gain is **about one seventh of the improvement needed on Kaggle**.

Increasing the correction to 1.5 times the log-odds change gained 0.00089 in CV and increased the NK-share bias. Choosing the scale on the other patients gained 0.00075 and also increased the bias. The trial uses the original correction.

The full-training booster changed 82 test calls, 59 of them in s5, and reduced the predicted NK share in s5 by about 0.68 percentage points. The best-case mathematical bound on its Kaggle gain is 0.00649. Reaching third at the recorded cutoff would require about 85% of that ceiling. There is no test label evidence for a gain of that size.

`logs/experiments/2026_12_01_deadline/trial_tnk_booster.csv` contains the local trial. Its 12,284 rows match the expected schema and the 20 bulk rows match file 5 byte for byte. A second run from cached predictions produced the same CSV byte for byte. The trial has no Kaggle score. s1 remains selected. No long ensemble was started.

The same directory contains the scripts and score tables. The dev test suite passed all 49 tests.
