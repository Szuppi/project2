# 18 — Third place and lineage specialists

Date: 2026-12-01 · Sweeps: `2026_12_01_tnk_references.py`, `2026_12_01_lineage_specialists.py`, `2026_12_01_bulk_update.py`

## The relative T/NK expert on Kaggle

Submission 7 (the relative tree at 30 %) scored **0.04578**, a gain of 0.00363 over submission 6. This was third place, 0.00043 ahead of fourth and 0.00247 behind first. From here on, every weight is chosen on local validation.

Out of fold, the tree saved 19.2 Brier units on true NK cells and 8.1 on true T cells. A uniform shift of the same net NK probability in each sample saved 20.6 on NK but lost 2.9 on T.

Variants of the expert (`2026_12_01_tnk_references`):

- The same trees on absolute expression alone made every patient worse.
- Ranks alone scored better overall (CV 0.04460 in place of the relative tree), but most of the gain was in P7.
- Ranks within library-size quartiles, two rank references, trees fit to the Brier score and fitted mixing weights gave no reliable further gain.

## Specialists for other lineage pairs

Myofibroblasts account for about a quarter of the remaining cell Brier error. Relative-expression specialists were fitted for pairs of lineages and applied only within each pair. For pairs with T and NK cells, the two count as one group, so their T/NK odds stay as they are.

| Cell predictions (bulk rows of submission 4) | CV score | Gain | Patients improved |
|---|---:|---:|---:|
| Submission 7 | 0.045031 | — | — |
| 30 % T+NK/Myofibroblasts, 50 % Fibroblasts/Myofibroblasts, 30 % T+NK/B cells | **0.043885** | 0.001146 | 5/5 |
| Recipe chosen by inner patient-out fits | 0.044101 | 0.000930 | 5/5 |

- The weights come from a small grid on the same five patients.
- The inner fits leave out both the outer held-out patient and the inner validation patient. The cached scANVI and T/NK steps below them may still have seen the outer patient's labels.
- Most of the gain is on true T cells, followed by Myofibroblasts, Endothelial cells and Fibroblasts.
- The 304 pericyte-like test cells keep their probabilities.

**Decision.** The fixed recipe became submission 8.

## Bulk rows

Refitting the two W-CLS members of the bulk ensemble with the new cell probabilities gained at most 0.00016 in CV, and 0.00004 with the step chosen on the other patients (`2026_12_01_bulk_update`). The bulk rows were kept.
