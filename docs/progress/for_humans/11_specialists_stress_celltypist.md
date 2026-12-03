# 11 — NK/T specialist, stress feature and CellTypist (2026-11-23)

**Starting point:** CV 0.0480 (15 seeds, group specialist with C 0.01).

| change | CV score | folds not worse | decision |
|---|---|---|---|
| NK vs T specialist for CD3⁺ cytotoxic cells, after the group specialist | 0.0476 | 5/5 | kept |
| stress score (z-scored within each sample) as a group-specialist feature | 0.0476–0.0478 alone | accepted | kept |
| both together | **0.0473** | 5/5 | **adopted (s2)** |
| stress genes removed from the specialists' inputs | 0.0480–0.0485 | – | rejected: more Myofibroblast → T errors |
| CellTypist immune model probabilities as a third blend member | 0.0471 | 2/5 | rejected: the whole gain is in P7 |

- **Why the NK/T gain is small.** NK is a phenotypic label here: it follows GNLY expression, and many cells labelled NK express CD3 or TRAC. The base model already separates the cytotoxic cells with AUC 0.95, so the specialist mostly re-uses that signal.
- **Why stress is a feature, not a nuisance.** The stressed T-like cells are exactly the ones labelled Myofibroblasts. Removing the stress genes makes these errors worse; giving the specialist an explicit stress score fixes some of them.
- **Contamination note (CellTypist).** Its models are trained on 18 immune studies, which could not all be checked. It was not adopted, so this does not arise.
