# Limits of post-hoc corrections (2026-12-01)

**Question:** can a correction applied after the models bring s1 (Kaggle 0.05274) below 0.04621? That needs a gain of more than 0.0065.

| Correction of the s1 cell probabilities | Change in the CV score, cell half (negative is better) |
|---|---|
| Temperature, chosen on the other patients | +0.0001 |
| Temperature and class biases, chosen on the other patients | +0.0032 |
| EM prior shift per sample | +0.0214 |
| Class biases and EM | +0.0274 |
| Oracle: best T/NK offset per patient | −0.0015 |
| Oracle: best temperature and class biases per patient | −0.0063 |
| Oracle: true composition used as the prior | +0.0065 |

- The oracles use the held-out labels, so they are limits and not methods. Correcting with the true composition makes the score worse, so the assumption behind prior correction does not hold here.
- Bulk corrections were tested earlier (log, 2026-11-27). Shrinkage and replicate pooling did not help.
- **Sample s5** may differ from the CV patients, because it has the most uncertain T/NK cells. If its true T/NK log-odds were 1 away from s1's, knowing this would gain about 0.004. At 1.5 it would gain 0.007 to 0.010. A correction of the same size in the wrong direction costs about three times the gain.
- The Kaggle scores of s1, s2 and s3 do not determine the size or the direction of this offset.

**Decision:** none yet. Nothing was built or submitted. Scripts and outputs are in `logs/experiments/posthoc_2026_12_01/`.
