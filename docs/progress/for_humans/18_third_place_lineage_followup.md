# 18 — Third place and lineage specialists

On 1 December 2026 the relative-expression T/NK file scored **0.04578**, gaining **0.00363** over the previous submission and putting Cell Me Maybe in third place. The screenshot records seven entries, a 0.00043 lead over fourth place and a 0.00247 gap to first. The affine file was unsubmitted. The team requested that further blending weights be justified using local validation.

## Where the relative-expression gain came from

The file changed only the split between T and NK cells. With the submitted files and rounded scores, the Brier loss bounds imply that at least **0.00240** of the gain came from cells whose most likely label stayed the same. Samples s5 and s6 together contributed at least **0.00185**. The bounds do not assign a definite gain to either sample alone. The Kaggle values are used only in this diagnostic.

In leave-one-patient-out validation the relative tree saved 19.2 Brier units on true NK cells and 8.1 on true T cells. A uniform shift moving the same net NK probability in each sample saved 20.6 on NK but lost 2.9 on T. Using the same trees and genes with absolute expression alone made every patient worse. Ranks alone scored better overall, with most of the gain in P7. Depth-matched ranks, two expression references, direct Brier regression and margin-specific weights gave no reliable further gain.

## Local-only follow-up

Myofibroblasts account for about a quarter of the remaining cell Brier error. Relative-expression specialists were fitted for lineage pairs and applied only within those pairs. For pairs involving T and NK, the two are one group. This preserves each cell's existing T/NK odds. Updating the two weighted least squares members of the bulk ensemble from the new cell probabilities gave no consistent gain, so the bulk predictions were retained.

| Validation recipe | Pooled CV ↓ | Gain | Patients improved |
|---|---:|---:|---:|
| Submitted relative T/NK file | 0.045031 | — | — |
| Three lineage corrections with fixed weights | **0.043885** | 0.001146 | 5/5 |
| Recipe selected by inner patient-out specialist fits | **0.044101** | 0.000930 | 5/5 |

The fixed file uses **30% T+NK/Myofibroblasts, 50% Fibroblasts/Myofibroblasts, and 30% T+NK/B cells**. The corrections are added against the same baseline. The weights were chosen from a small grid on training-fold results. The inner fits exclude both the outer held-out patient and the inner validation patient when training new specialists. The existing scANVI and T/NK pipeline is cached, so its inner baseline predictions may have used the outer patient's labels. The five-patient CV is an imperfect estimate of transfer. Most of the fixed recipe's local Brier gain is on true T cells, followed by Myofibroblasts, Endothelial cells and Fibroblasts.

The candidate is `logs/experiments/2026_12_01_third/trial_lineage_local.csv`. The 20 bulk rows and 304 pericyte-like cells are copied byte for byte from the submitted relative tree. The pericyte gate covers only three labelled cells locally. Refitting all three specialists and re-exporting from the same baseline and calibration inputs produced a byte-identical CSV. All 49 dev tests passed. The candidate has no Kaggle result.

## Reproduction

Use the project Python environment in the dev worktree and make the previous and current experiment scripts available. Generate the relative baseline from the original data before applying the new specialists.

```bash
export ML4G_LOGS_DIR="$PWD/../../logs"
export PYTHONPATH="$PWD:$PWD/sweeps:$ML4G_LOGS_DIR/experiments/2026_12_01_fourth"
OMP_NUM_THREADS=20 OPENBLAS_NUM_THREADS=20 MKL_NUM_THREADS=20 \
  python "$ML4G_LOGS_DIR/experiments/2026_12_01_fourth/reproduce.py" relative /tmp/relative_baseline.csv
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 \
  python "$ML4G_LOGS_DIR/experiments/2026_12_01_third/prepare_lineage_trial.py" \
  pairs_b_30 /tmp/lineage_submission.csv --base /tmp/relative_baseline.csv
```

The original GPU environment is needed for exact reconstruction of the relative baseline. The full raw-data run was not started.

## Kaggle forecast with the clarified selection rule

The team clarified that public scores may inform model and weight choices. The reasoning for each coefficient should be recorded. The lineage CSV already used the CV-selected 0.30, 0.50 and 0.30 weights above. This forecast left both CSVs unchanged.

| File | Local pooled CV | Kaggle |
|---|---:|---:|
| Submitted relative tree | 0.045031 | 0.04578 observed |
| Three lineage corrections | 0.043885 | about **0.0445** forecast |
| Earlier affine T/NK plus pericyte | 0.045796 | about **0.0477** forecast |

Transferring the fixed or inner-selected lineage CV gains directly from 0.04578 gives 0.04463 or 0.04485. The normalized squared probability change is 1.70 times as large on test as in CV. Assuming full transfer of the gain per unit of movement gives 0.04384 using the fixed recipe. As a working forecast, use the inner-selected CV gain and halve the additional movement adjustment, which gives 0.04453. These scenarios are sensitive to transfer across patients and do not form a prediction interval.

The test lineage update is almost orthogonal to the three directions with known Kaggle scores. Thus those scores establish the baseline but contribute very little direct evidence about the new adjustment. The same decomposition explains why the affine file is less attractive now. Its known directions explain about 94% of its squared movement and imply 0.04773 with zero credit for the remaining component, or 0.04774 with that component estimated from validation.

The calculations are in `kaggle_forecast.csv` and `estimate_kaggle.py` in the third-place experiment directory.

## Options for the two slots after lineage

The sequence considered is to measure the lineage correction by itself and then strengthen the scored relative-tree T/NK correction on the best measured base. The relative correction was worth 0.00363 at unit strength and has estimated Brier curvature 0.00091. A 1.75× step raises the original 30% specialist weight to 52.5% within the T/NK group. It preserves the lineage file's T+NK mass, other cell types, protected cells, and bulk rows.

On the lineage base, the 1.75× follow-up scores 0.043979 locally and has an expected additional Kaggle gain of 0.001523. Scores already observed bound that gain to 0.001406–0.001594, conditional on the recorded input files and scoring rule. If lineage scores 0.04450, the resulting score estimate is 0.04298 (bound about 0.04290–0.04310 including rounding). This is evidence from the Kaggle loss curve, accompanied by a small local loss against the unamplified lineage file.

The partial pericyte treatment can add 0.00044–0.00052 if those cells are still held at the relative baseline. It gives an independent option when the next result is close to second. If lineage loses to the relative incumbent, a 2.25× relative step plus 45% of the prior pericyte correction on the incumbent projects to 0.04333 (score-compatible range about 0.04322–0.04351). Its local score is 0.045555. Doubling up on the lineage correction alone has less headroom. The approximate single-direction optimum can beat 0.04351 only if the unit lineage file is already near 0.04385 or lower.

`next_slot_scenarios.py` and `next_slot_scenarios.csv` contain the calculations. These are conditional scenarios only. No follow-up CSV was exported.
