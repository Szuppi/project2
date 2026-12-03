# ML4G Project 2: cell-type annotation and bulk deconvolution

The selected (best) Kaggle submission has a public score of **0.04457**, finishing at $3^{\mathrm{rd}}$ place of the competition. Local leave-one-patient-out cross-validation scored 0.0449. The submission `.csv` file is `submission_package/logs/sweep_outputs/run_submission/submission.csv`.

## Setup

```bash
conda env create -f environment.yml   # run from the folder of this README
conda activate ml4g_project2
```

This environment also installs this folder as the package `codebase` (`pip install -e .`). It was built with PyTorch for CUDA 12.8 and run on one NVIDIA RTX 5060 Laptop GPU (8 GB).

## Data

Put the competition files into `data/`, next to this README:

```
data/train_sc.h5ad  data/test_sc.h5ad  data/train_bulk.csv  data/train_bulk_props.csv
data/test_bulk.csv  data/bulk_metadata.csv  data/sample_submission.csv
```

## Run

```bash
python sweeps/run_submission.py   # writes logs/sweep_outputs/run_submission/submission.csv
```

The outputs were generated in about 6 hours on an RTX 5060 Laptop GPU. Finished models are cached in `logs/experiments/`, so an interrupted run resumes. Start with an empty `logs/` folder to run from scratch.

Seeds are fixed and deterministic GPU kernels are enforced. The logistic regressions depend on the number of BLAS threads, so the script uses 20, as on the machine that made the submission.

No pretrained models or external annotations are used. The T/NK expert uses small hand-written gene lists in `codebase/features/modules.py` (five gene modules: the dissociation stress response after [van den Brink et al., 2017](https://doi.org/10.1038/nmeth.4437), and canonical cytotoxic, T-cell, NK-receptor and stromal genes) and in `codebase/models/annotation/tnk_expert.py` (canonical T and NK marker genes).
