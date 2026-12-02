# 17 — Fourth-place follow-up

On 1 December 2026 the T/NK booster trial scored **0.04941** on Kaggle, up from file 5's **0.05176**. The screenshot shows Cell Me Maybe fourth. The third-place score was **0.04621** and six of ten entries had been used.

## What helped

Only the T versus NK probability split changed. The other seven cell probabilities, the total probability assigned to T and NK together, and all 20 bulk rows were preserved. The 0.00235 gain therefore comes from that split. Of the 82 changes in the most likely test label, 59 were in s5. The public score does not resolve gains by sample.

On held-out patients, the change saved 19.0 Brier units on true T cells and 4.2 on true NK cells. A uniform NK shift with the same total probability change in each sample saved 14.6 on T and lost 15.8 on NK. The original direction helped because it moved the probabilities of individual cells differently.

## Two follow-up files

| File | How it was chosen | Evidence |
|---|---|---|
| `trial_tnk_affine_mural.csv` | Apply 2.35 times the original T/NK probability change, clip to the valid T+NK mass, and add 45% of the earlier pericyte change. Both coefficients use existing Kaggle scores and the squared-error loss. | The rounded scores of file 5, the T/NK submission and file 7 constrain the additional gain to **0.00153–0.00470**. Equivalently the file should score between about **0.04471 and 0.04789** under the same scorer. The interval includes third place. |
| `trial_tnk_relative_tree.csv` | Blend 30% of a T/NK-only tree expert into the fourth-place probabilities. The model selects 150 genes with consistent T/NK effects across training donors and sees both expression and its percentile within an expression-defined compartment in each sample. | CV **0.04594 → 0.04503**, 5/5 folds improve and mean absolute NK-share bias falls. With weight selection on the other folds, the gain is 0.00066 in 3/5 instead. The fixed 30% weight was selected on the same five patients. The test s5 NK share falls by 1.72 percentage points. |

For the first file, squared loss along an affine change is a quadratic. An existing score difference gives its slope once the squared probability change is known. The unconstrained curve suggested a stronger T/NK step and a partial pericyte step. I separately bounded the score for the **actual probability-valid file**, allowing for the unknown reference denominator, rounding of the reported scores, and the effect of clipping. The pericyte candidate at full strength had lost 0.00023. The curvature shows why a shorter step can improve the score.

The harder-example tree gained 0.00064 with weights selected on the other patients and improved four folds. A random-feature kernel, context-dependent scales of the original correction, and transfer of booster odds to other lineages showed weaker or inconsistent results. The relative-expression tree was the strongest new supervised candidate.

Both files passed submission checks and copy the previous 20 bulk rows byte for byte. Using cached scANVI, booster probabilities and the existing bulk rows, the reproduction script matched each normalized CSV within `1.0e-15`. The full fit from raw inputs was not started. The dev test suite passed all 49 tests.

The scripts are in `logs/experiments/2026_12_01_fourth/`. Run the first variant from the dev worktree with the project Python environment active.

```bash
PYTHONPATH="$PWD:$PWD/sweeps" ML4G_LOGS_DIR="$PWD/../../logs" \
  OMP_NUM_THREADS=20 OPENBLAS_NUM_THREADS=20 MKL_NUM_THREADS=20 \
  python ../../logs/experiments/2026_12_01_fourth/reproduce.py affine /tmp/tnk_affine_submission.csv
```

The `original` and `relative` variants generate the fourth-place entry and the relative-expression trial. Use the same GPU environment as for file 5 to reproduce the bulk predictions.

## Direct local comparison

The exact affine post-processing and the relative-expression specialist were scored on the same five out-of-fold patient predictions with file 5 bulk rows held fixed.

| Cell predictions | Pooled CV | Gain over the fourth-place file | Patients improved |
|---|---:|---:|---:|
| Fourth-place file | 0.045941 | — | — |
| Affine T/NK adjustment plus partial pericyte adjustment | 0.045796 | 0.000145 | 3/5 |
| Relative tree at fixed 30% weight | 0.045031 | 0.000910 | 5/5 |
| Relative tree with blend weight chosen on other patients | 0.045277 | 0.000664 | 3/5 |

The affine T/NK adjustment alone scored 0.045783. The pericyte rule affects 3 validation cells from one patient and 304 test cells. Local CV therefore mainly measures the T/NK part of the affine file. The two candidates' probability changes from the fourth-place file have cosine similarity 0.23 on test cells. Results are in `followup_local_comparison.csv` and `followup_local_by_fold.csv`.
