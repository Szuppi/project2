# 09 — Does the specialist want more genes?

## Question
- In deconvolution, using all genes beat using a few marker genes. Is the same true for the T/NK/Myofibroblast specialist?
- Tested 50, 100, 200, 500 or 1000 genes per type, the 2000 HVGs of the base model, and all 7,725 genes. Each was tried with 6 regularisation strengths (C 0.001–0.3) and 4 values of β, on the 15-seed base: 168 configurations in total.

## Answer: no
- **Each step up in genes is worse**, at every C and β. Best S_pooled per gene set: 50 → .0478, 100 → .0483, 200 → .0488, 500 → .0490, 1000 → .0492, HVG → .0493, all → .0493 (current .0485).
- With many genes the specialist only helps when it gets little weight (β 0.1), and even then it is worse than today's 50 genes. The group has only ≈ 340 Myofibroblasts, so extra genes mostly add noise.

## What does help a little: stronger regularisation
- With 50 genes per type, C 0.003–0.01 instead of 0.1: S_pooled **0.0485 → 0.0478–0.0480**. All of these pass the acceptance rule.
- Most of the gain is on P2. Without P2 the gain is only ≈ 0.0001–0.0002, and the best one (C 0.003, β 0.4) makes P4 worse. The safest variant is **C 0.01, β 0.25** (0.0480, 4 of 5 folds not worse).
- Not applied to the submission; your call.

## Checks
- The existing configuration is unchanged: same cache entry, the refit is bit-identical, it reproduces 0.0485, and `run_submission.py` gives a byte-identical submission.
- The runtime is fine: an all-genes fit takes ≈ 10 s per fold, and the whole sweep took 28 min.

**Decision (2026-11-23):** C 0.01, β 0.25 is kept on the dev branch as an accepted but unsubmitted improvement (CV 0.0480). Not resubmitted; main is unchanged.
