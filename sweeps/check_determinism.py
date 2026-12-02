"""Check that the submission pipeline gives identical results when run twice with the same seeds.

A reduced version of `run_submission.py` (2 scANVI seeds, short training, a
stratified 20 % of the training cells, all test cells, short booster, expert
and bulk network fits) is run three times, each time in a fresh process. Runs 1
and 2 start with an empty cache. Run 3 reuses the cache of run 2, so it also
checks that the later steps do not depend on whether scANVI was trained in the
same process. The three submission files must be byte-identical. The reduced
run goes through every component of the full pipeline.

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
    config.booster = replace(config.booster, max_iter=10)
    config.tnk_expert = replace(config.tnk_expert, max_iter=20)
    learner = replace(config.bulk.learner, n_per_sample=100, epochs=2, seeds=(0, 1), replicates=2)
    config.bulk = replace(config.bulk, learner=learner)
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
    for run, cache in ((1, "run_1"), (2, "run_2"), (3, "run_2")):
        run_dir = CHECK_DIR / f"run_{run}"
        run_dir.mkdir(parents=True)
        print(f"run {run}: fresh process, cache of {cache}", flush=True)
        environment = {**os.environ, "ML4G_LOGS_DIR": str(CHECK_DIR / cache / "logs")}
        subprocess.run(
            [sys.executable, __file__, "--single-run", str(run_dir)], env=environment, check=True
        )
        submissions.append(run_dir / "submission.csv")

    if all(filecmp.cmp(submissions[0], other, shallow=False) for other in submissions[1:]):
        print("deterministic: the three submission files are byte-identical")
        return
    first, *others = (pd.read_csv(path, index_col="id") for path in submissions)
    differences = [np.abs(first - other.loc[first.index]).to_numpy().max() for other in others]
    sys.exit(f"NOT deterministic: largest differences of runs 2 and 3 to run 1 are {differences}")


if __name__ == "__main__":
    pin_threads()
    if len(sys.argv) == 3 and sys.argv[1] == "--single-run":
        single_run(Path(sys.argv[2]))
    else:
        main()
