# ML4G Project 2: cell-type annotation and bulk deconvolution

Selected Kaggle submission: public score **0.05274**. Local leave-one-patient-out
cross-validation of the same pipeline: 0.0485.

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
python sweeps/check_determinism.py   # optional: two reduced runs must be byte-identical (~5 min)
pytest tests                         # optional: unit tests
```

`run_submission.py` takes about 17 hours on the GPU above. Most of that time goes to 15 scANVI
seeds × (5 cross-validation folds + 3 test patients). Every scANVI prediction is cached in
`logs/experiments/`, so an interrupted run continues where it stopped. All random seeds are fixed
(NumPy, PyTorch, scvi-tools, scikit-learn) and deterministic GPU kernels are enforced. Running from an
empty cache reproduces the submitted file.

The submitted file was produced with 20 BLAS/OpenMP threads (the core count of the machine above).
The logistic regression fit depends on the thread count: with 8 threads the test probabilities differ
by up to 0.0017. To reproduce the file on another machine, set the count before running:

```bash
OMP_NUM_THREADS=20 OPENBLAS_NUM_THREADS=20 MKL_NUM_THREADS=20 python sweeps/run_submission.py
```

Equality of the last digits also requires the same CPU kernels, GPU, driver and library versions.

## What the code does

Validation is leave-one-patient-out (5 folds) on the training data, with the competition score
computed per fold. Every model choice and every temperature below was fit on these out-of-fold
predictions.

1. **Cell annotation** (`codebase/models/annotation/`, `codebase/experiments/cell_pipeline.py`)
   - scANVI (2000 HVGs, raw counts, sample as batch key) trained on the labelled training cells
     together with the unlabelled cells to be predicted. On the test set it is fit once per test
     patient, as in cross-validation.
   - 15 seeds are averaged and blended 0.8 / 0.2 with a logistic regression on log-normalised HVGs.
   - A specialist logistic regression for the confused group T cells / NK cells /
     Myofibroblasts redistributes the probability mass within that group (weight 0.25).
   - Temperature scaling calibrates the probabilities for the Brier score.
2. **Bulk deconvolution** (`codebase/models/deconvolution/wcls.py`, `codebase/experiments/pipeline.py`)
   - Every test bulk sample comes from a tissue whose single cells we also have. Its signature
     matrix is therefore built from that sample's own cells, weighted by the predicted cell-type
     probabilities.
   - A per-gene single-cell-to-bulk bias is learned on the 12 training bulks.
   - The proportions are estimated by weighted constrained least squares (non-negative, summing to
     one) on all genes, with inverse residual-variance gene weights.

Layout: `codebase/features/` holds the preprocessing (HVGs, normalisation, markers, signatures),
`codebase/models/` the models, `codebase/experiments/` folds, metrics, calibration and the
pipelines, `sweeps/` the scripts that run them, and `tests/` the unit tests.

No external marker gene lists, annotations or pretrained models were used.

The development history, including the experiments behind every choice above, is in
`notebooks/project_walkthrough.ipynb` of the GitHub repository.
