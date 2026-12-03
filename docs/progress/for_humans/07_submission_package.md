# 07 — Submission package, walkthrough notebook and determinism check

Date: 2026-11-22

## Branches
- `main` is the submission branch and the only one with `submission_package/`.
- `cell-me-maybe-dev` is the development branch from now on. It has everything except the package.
- The root README is identical to the package README on both branches.

## Reproducing the submission
- `python sweeps/run_submission.py` is the single entry point. It writes `logs/sweep_outputs/run_submission/submission.csv`.
- From the existing caches it reproduces the submitted file exactly (largest difference 0.0).
- `submission_package/` holds only the code this script imports, the environment and the README. Unused modules were removed whole, and at the time every kept file was identical to the repo version.

## Determinism
- `python sweeps/check_determinism.py` runs a reduced pipeline twice from empty caches in fresh processes. The reduced run uses 2 seeds, short training and 20 % of the training cells.
- The two submission files were byte-identical (≈ 2 min per run).
- It is a quick check after code changes, instead of a full rerun.
- A full from-scratch run of the package (empty cache, 2026-11-22/23, ≈ 17 h) wrote a submission file that is byte-identical to the submitted one.

## Walkthrough notebook
- `notebooks/project_walkthrough.ipynb`, generated from `project_walkthrough.py`, walks through the pipeline from the baseline to the selected submission. It ends with a summary of all models and the Kaggle submissions.
- It reads `notebooks/walkthrough_data/`, which `notebooks/export_walkthrough_data.py` exports from `logs/`.
