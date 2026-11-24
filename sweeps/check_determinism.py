"""Check that the submission pipeline gives identical results when run twice with the same seeds.

A reduced version of `run_submission.py` (2 scANVI seeds, short training, a
stratified 20 % of the training cells, all test cells) is run twice, each time
in a fresh process with an empty cache, and the two submission files must be
byte-identical. The reduced run goes through every component of the full
pipeline: cross-validated scANVI and logistic regression, temperature fits,
both specialists (with the stress feature and the cytotoxic gate), the
per-patient scANVI fits on the test set and the bulk deconvolution. It takes about 5 minutes on one GPU.

What it cannot show: randomness in a code path that only the full
configuration reaches, and equality across different GPUs, drivers or library
versions (deterministic GPU kernels are only reproducible on the same stack).
"""

import filecmp
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from run_submission import SubmissionConfig, predict_test, write_outputs

from codebase.experiments.threads import pin_threads
from codebase.features.io import load_bulk, load_single_cell
from codebase.paths import LOGS_DIR

TRAIN_FRACTION = 0.2
CHECK_DIR = LOGS_DIR / "determinism_check"


def reduced_config() -> SubmissionConfig:
    config = SubmissionConfig()
    scanvi = replace(config.blend.scanvi, scvi_epochs=20, scanvi_epochs=5)
    config.blend = replace(config.blend, scanvi=scanvi, n_scanvi_seeds=2)
    return config


def stratified_subset(sc, fraction: float, seed: int = 0):
    """The same fraction of every (sample, cell type) group, so that every fold keeps all types."""
    rng = np.random.default_rng(seed)
    groups = pd.Series(sc.samples + "|" + sc.adata.obs["cell_type"].astype(str).to_numpy())
    keep = np.zeros(sc.adata.n_obs, dtype=bool)
    for index in groups.groupby(groups).groups.values():
        n_keep = int(np.ceil(fraction * len(index)))
        keep[rng.choice(np.asarray(index), n_keep, replace=False)] = True
    return sc.subset(keep)


def single_run(run_dir) -> None:
    config = reduced_config()
    sc = stratified_subset(load_single_cell("train"), TRAIN_FRACTION)
    bulk = load_bulk("train")
    test_sc, test_bulk = load_single_cell("test"), load_bulk("test")
    cells, bulk_pred, temperatures = predict_test(config, sc, bulk, test_sc, test_bulk)
    write_outputs(run_dir, config, test_sc, test_bulk, cells, bulk_pred, temperatures)


def main() -> None:
    shutil.rmtree(CHECK_DIR, ignore_errors=True)
    submissions = []
    for run in (1, 2):
        run_dir = CHECK_DIR / f"run_{run}"
        run_dir.mkdir(parents=True)
        print(f"run {run}: fresh process, empty cache in {run_dir}", flush=True)
        environment = {**os.environ, "ML4G_LOGS_DIR": str(run_dir / "logs")}
        subprocess.run(
            [sys.executable, __file__, "--single-run", str(run_dir)], env=environment, check=True
        )
        submissions.append(run_dir / "submission.csv")

    if filecmp.cmp(*submissions, shallow=False):
        print("deterministic: the two submission files are byte-identical")
        return
    first, second = (pd.read_csv(path, index_col="id") for path in submissions)
    difference = np.abs(first.to_numpy() - second.loc[first.index].to_numpy()).max()
    sys.exit(f"NOT deterministic: largest difference between the runs is {difference:.3g}")


if __name__ == "__main__":
    pin_threads()
    if len(sys.argv) == 3 and sys.argv[1] == "--single-run":
        single_run(Path(sys.argv[2]))
    else:
        main()
