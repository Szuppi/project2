# 06 — Fifteen seeds and the first submissions

## Fifteen scANVI seeds
- Ten more seeds were trained (same setup, held-out patient as the only unlabelled pool).
- The best local S_pooled is 0.0474 with 5 seeds, 0.0485 with 10 seeds and 0.0485 with 15 seeds.
- The difference is entirely P7. P7 accuracy is bimodal across seeds (≈ .97 or ≈ .93–.95). Seeds 0–4 all happened to be in the good mode; 3 of the 10 new seeds are not.
- So 0.0475 was a lucky draw. **0.0485 is the honest local reference.** The best weight (0.8–0.9) and β (0.25) did not move.
- 15 seeds are used for the final fit anyway: averaging protects the test prediction against bad seeds we cannot recognise there.

## Two submissions (not submitted)
| protocol | how scANVI saw the test cells | file |
|---|---|---|
| pooled | all four test samples together | `logs/sweep_outputs/2026_11_21_final_fit_protocols/seeds15_w0.8_beta0.25_pooled/submission.csv` |
| per_patient | one fit per test patient (s5 / s6 / s9+s10), as in CV | `logs/sweep_outputs/2026_11_21_final_fit_protocols/seeds15_w0.8_beta0.25_per_patient/submission.csv` |

- The two are nearly identical: 99.1 % of cells keep their argmax (105 of 12,264 change), and compositions differ by ≤ 0.002. Expect Kaggle scores within ≈ 0.001 of each other.
- Fixed on the way: the per-patient P5 fit left a mini-batch of one cell, which BatchNorm cannot train on. That batch is now dropped in this case only.

## Open
- After the Kaggle scores come in: compare them with 0.0485, then decide on the ~300 mural-like test cells (see 05).
