# 13 — Kaggle results, return to s1, bulk ensemble (2026-11-26 to 2026-12-01)

## Submissions (4 of 10 used)

| file | CV S | Kaggle |
|---|---|---|
| s1 (21 Nov) | 0.04853 | 0.05274 |
| s2, dev best | 0.04732 | 0.05354 |
| s3, scArches | 0.04632 | 0.05556 |
| **file 5: s1 cells + bulk ensemble x3** | 0.04670 | **0.05176** |

Leaderboard on 1 Dec: 0.04331, 0.04351, 0.04621, 0.04972, then us (5th). From file 5, 4th place needs more than 0.0020 and 3rd more than 0.0056.

## Decisions

| question | evidence | decision |
|---|---|---|
| Which model is the baseline? | s2 and s3 have a better CV score than s1 but a worse Kaggle score | back to s1 |
| How do we avoid this again? | s2 and s3 raise the NK-share bias, and one fold supplies more than half of their gain | three extra guards next to the acceptance rule. They come from a pattern seen after three Kaggle scores, so they are weak evidence |
| Were the s2 and s3 changes wrong? | a change d without information costs \|d\|² in Brier score. With estimated reference values, s1→s2 cost what a change without information would (+0.0008). s1→s3 was slightly informative, but the step was too large | "T/NK changes were wrong" is not established: one score cannot separate the cell and bulk effects |
| Bulk ensemble: mean of W-CLS, W-CLS with trimmed gene bias, and a network trained on simulated bulks | converged CV gain about 0.00175, about 4/5 folds not worse. On P7 it holds for sample s8 but not for s7. Kaggle gain 0.00098 | used in file 5 |
| Average 10 networks instead of 3? | two sets of 10 differ by 4e-5, above the limit of about 3e-5 set beforehand. The change in the test bulks is tiny | no extra file |
| Other bulk network settings (9 variants, 3 seed sets each) | none improves all three sets with a mean gain of at least 0.0003 | rejected. The last 4 were chosen after seeing the first 5 and use the same 12 bulks |
| scANVI specialist, training-patient bagging, larger scANVI inputs, probability softening | no variant passes; the best specialist gains only 0.0004 | rejected |
| scANVI classification weight (10, 100), linear classifier, 20 fine-tuning epochs | worse than the default on average over 3 seeds; with P7's endothelial cells fixed, weight 10 gains 0.0009, below the 0.001 limit | rejected |
| 60 fine-tuning epochs instead of 30 | single seeds gain 0.0030 on average (3 of 3), but the average of 3 seeds gains only 0.0004 (0.0001 with P7's endothelial cells fixed). It raises the NK-share bias, and P3 gains while P2 gets worse, so two guards fail | no further seeds. The rule set beforehand would have allowed them; the averaged check was added after that result |
| 100 fine-tuning epochs (added after seeing the first seed) | 0.0007 worse on average over 3 seeds and 0.0033 worse with P7's endothelial cells fixed. The average of 3 seeds is also worse (0.0007), with a larger NK-share bias | rejected |

## Pericyte files (6 and 7)

These change 304 test cells picked by the pericyte marker rule; the bulk rows are the same as in file 5. The true labels of these cells are unknown, so CV cannot test the change. In the label scenarios we computed, file 7 changes S by −0.0025 (all Myo) to −0.0002 (all Endo). If the model's current probabilities are right, it worsens S by 0.0023. Except for that last case, the scenarios favour the files. File 7 could just reach 4th place; neither file can reach 3rd. Both are built and checked.

## Reproducibility

- A selected submission that cannot be reproduced from the Moodle code is removed from the ranking. The package on main reproduces s1 only.
- If nothing is selected on Kaggle, the best eligible score counts, which is now file 5. **So s1 (0.05274) has to be selected by hand** unless the code for another file is in the package.
- Reproducing file 5 from scratch takes about 5–6 h. Files 6 and 7 also need the pericyte rule applied after the bulk step.
- Network runs on the GPU are bit-identical. GPU and CPU bulk predictions differ by up to 0.0024, so exact reproduction needs the GPU.
