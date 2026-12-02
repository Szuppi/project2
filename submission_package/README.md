# ML4G Project 2: cell-type annotation and bulk deconvolution

Selected Kaggle submission: public score **0.04457**. The same cell model with the bulk ensemble
scores 0.0449 in local leave-one-patient-out cross-validation.

## Setup

```bash
conda env create -f environment.yml   # run from the folder of this README
conda activate ml4g_project2
```

This environment also installs this folder as the package `codebase` (`pip install -e .`). It was
built with PyTorch for CUDA 12.8 and run on one NVIDIA RTX 5060 Laptop GPU (8 GB).

## Data

Put the competition files into `data/`, next to this README:

```
data/train_sc.h5ad  data/test_sc.h5ad  data/train_bulk.csv  data/train_bulk_props.csv
data/test_bulk.csv  data/bulk_metadata.csv  data/sample_submission.csv
```

## Run

```bash
python sweeps/run_submission.py      # writes logs/sweep_outputs/run_submission/submission.csv
python sweeps/check_determinism.py   # optional: three reduced runs must be byte-identical
pytest tests                         # optional: unit tests
```

A CUDA GPU is required. On the machine above, the 15 scANVI seeds × (5 cross-validation folds +
3 test patients) take about 5 hours, the bulk networks about half an hour and the gene boosters about
20 minutes on the CPU. Out-of-fold predictions and scANVI test predictions are cached in
`logs/experiments/`, so an interrupted run reuses the finished ones. Start with an empty `logs/`
folder for a run from scratch.

All random seeds are fixed (NumPy, PyTorch, scvi-tools, scikit-learn) and deterministic GPU kernels are
enforced. The logistic regression depends on the number of BLAS threads (with 8 threads, test
probabilities differ by up to 0.0017), so the scripts use 20, the core count of the machine above.
The bulk networks draw random numbers on the GPU, so a CPU run would give different results.
Reproducing the last digits also requires the same CPU kernels, GPU, driver and library versions.

## What the code does

Validation is leave-one-patient-out (5 folds) on the training data. Every temperature below is fit on
these out-of-fold predictions.

1. **Base cell annotation** (`codebase/models/annotation/`, `codebase/experiments/cell_pipeline.py`)
   - scANVI (2000 HVGs, raw counts, sample as batch key) trained on the labelled training cells
     together with the unlabelled cells to be predicted. On the test set it is fit once per test
     patient, as in cross-validation.
   - 15 seeds are averaged and blended 0.8 / 0.2 with a logistic regression on log-normalised HVGs.
   - A specialist logistic regression for the confused group T cells / NK cells /
     Myofibroblasts redistributes the probability mass within that group (weight 0.25).
   - Temperature scaling calibrates the probabilities for the Brier score.
2. **T/NK split** (`gene_booster.py` and `tnk_expert.py` in `codebase/models/annotation/`)
   - The split of each cell's T + NK probability is taken from a second version of the base model,
     in which gradient-boosted trees on the HVGs replace the logistic regression.
   - It is then averaged with equal weight with a T/NK expert: the mean of five boosted-tree models,
     each trained without one training patient. Each model uses 150 genes whose T/NK difference is
     consistent across its patients, five module scores and the library size. Each feature is used
     as its value and as its rank within the sample.
   - The T + NK probability of each cell and the other seven types do not change.
3. **Bulk deconvolution** (`codebase/models/deconvolution/`, `codebase/experiments/pipeline.py`)
   uses the cell probabilities of step 1 and averages three estimates with equal weight:
   - Weighted constrained least squares (non-negative, summing to one) on all genes. The signature
     of a bulk is built from the cells of its own tissue sample, weighted by their predicted
     probabilities. A per-gene single-cell-to-bulk bias (median log ratio) and inverse
     residual-variance gene weights are learned on the 12 training bulks.
   - The same method with a 30 %-trimmed mean (at each end) of the log ratios as the gene bias.
   - The mean of nine neural networks (three simulations with three seeds each), trained on bulks
     simulated from the training cells and from the target cells with their predicted types.

## How the settings were chosen

Cross-validation was used to develop and compare the models, but it did not always rank submissions
in the same order as Kaggle. Kaggle scores of complete submissions therefore also guided the choices.
Two later versions of the base model with better cross-validation scores did worse on Kaggle, so the
first version was kept. Work on the T/NK split continued because its first two steps improved the
Kaggle score (0.05176 to 0.04941 to 0.04578). Averaging the T/NK trees over left-out patients and
raising their weight from 30 % to 50 % gave 0.04457. In cross-validation, 40 % was slightly better
than 50 % (0.04487 and 0.04490), and neither gain over the previous version (0.04503) was reliable
when the weight was chosen on the other patients. A separate combination of earlier submissions, with
weights fitted to their Kaggle scores, had also pointed to a stronger T/NK correction before the 50 %
weight was chosen. That combination was not submitted and is not part of this code.

Layout: `codebase/features/` holds the preprocessing (HVGs, normalisation, markers, signatures),
`codebase/models/` the models, `codebase/experiments/` folds, metrics, calibration and the
pipelines, `sweeps/` the scripts that run them, and `tests/` the unit tests.

No external marker gene lists, annotations or pretrained models were used.

The development history, including the experiments behind every choice above, is in
`notebooks/project_walkthrough.ipynb` of the GitHub repository.
