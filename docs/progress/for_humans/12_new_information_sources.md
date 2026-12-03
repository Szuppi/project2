# 12 — Searching for new information (2026-11-24)

Kaggle: #1 0.04621, #2 0.05051, ours 0.05274 (CV 0.0485). Beating #1 needs CV ≈ 0.0425. The development pipeline (s2) scores 0.0473.

| idea | result | verdict |
|---|---|---|
| KL warm-up variants of scVI/scANVI | best mean 0.0518 vs 0.0528 single-seed, but worse on P1 and P2 in every seed | rejected |
| cell order / barcodes | random with respect to label | no signal |
| labels = clusters of all samples integrated together | cluster purity ≤ 0.951 for T/NK vs model 0.967; transfer gains come from P7 only | rejected |
| ambient RNA | contamination ≤ 0.26 %, does not predict errors | nothing to remove |
| TCR/CD3 rule for NK vs T | TCR transcripts in 85 % of NK-labelled cells | fights the labels |
| imputing missing NK genes from public PBMC data | Brier worse in every variant | rejected |
| cross-patient kNN as an extra model | −0.0009, but 95 % of it is the P7 endothelial artefact; worsens s5 | rejected |

**Conclusion.** 42 % of the remaining cell error comes from cells that every model gets wrong the same way. No data we have separates those cells across patients. The labels follow per-cell expression on genes partly absent from our panel, plus patient-specific conventions.

Still queued:
- scArches query mapping: train on the training cells only, then map the test cells. It ranks first in the Open Problems label-projection benchmark.
- layer norm.
- a cell-cycle feature.

The mural-cell convention (≈ −0.003 to −0.005) remains deferred.

## Update: mural cells and model diversity

| idea | result | verdict |
|---|---|---|
| mural-cell convention | 304 test cells match a label-free pericyte marker rule (RGS5 > 1.5, LUM = CFD = 0, no immune or endothelial markers) against only 3 training cells; their true labels are unknown, so CV cannot validate it; the safest rule is a ±0.001 test-only bet | implemented as an option, off |
| 10 new model families (SVM, LDA/QDA, forests, SingleR-style, naive Bayes, PCA logreg, marker logreg, kNN) | errors strongly correlated with ours; 26 % of the error is in cells where all 19 model families agree on the same wrong label; nested blends are worse | rejected |
