"""Bookkeeping for a sweep: a log file, one readable folder per configuration, a summary table.

For a sweep file sweeps/<name>.py, everything is written under

    logs/sweep_outputs/<name>/sweep.log               progress log
    logs/sweep_outputs/<name>/<label>/                predictions, fitted model, submission
    logs/metrics_scores/<name>/<label>.json           scores of one configuration
    logs/metrics_scores/<name>/<label>_folds.csv      per-fold scores
    logs/metrics_scores/<name>/summary.csv            one row per configuration

where <label> spells out the configuration, e.g. hvg2000_C0.05_std1_embefore.
"""

import json
import logging
import subprocess
from pathlib import Path

import pandas as pd

from codebase.paths import METRICS_DIR, REPO_ROOT, SWEEP_OUTPUT_DIR


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


class Sweep:
    def __init__(self, name: str):
        self.name = name
        self.output_dir = SWEEP_OUTPUT_DIR / name
        self.metrics_dir = METRICS_DIR / name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.log = self._make_logger()

    def _make_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"sweep.{self.name}")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            formatter = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
            for handler in (
                logging.FileHandler(self.output_dir / "sweep.log"),
                logging.StreamHandler(),
            ):
                handler.setFormatter(formatter)
                logger.addHandler(handler)
        return logger

    def run_dir(self, label: str) -> Path:
        path = self.output_dir / label
        path.mkdir(parents=True, exist_ok=True)
        return path

    def is_done(self, label: str) -> bool:
        return (self.metrics_dir / f"{label}.json").exists()

    def record(self, label: str, config: dict, metrics: dict, fold_metrics: pd.DataFrame) -> None:
        payload = {"label": label, "config": config, "git_commit": git_commit(), "metrics": metrics}
        (self.metrics_dir / f"{label}.json").write_text(json.dumps(payload, indent=2))
        fold_metrics.to_csv(self.metrics_dir / f"{label}_folds.csv")

    def summary(self, rank_by: str = "S_pooled") -> pd.DataFrame:
        rows = []
        for path in sorted(self.metrics_dir.glob("*.json")):
            payload = json.loads(path.read_text())
            rows.append({"label": payload["label"], **payload["config"], **payload["metrics"]})
        table = pd.DataFrame(rows)
        if not table.empty:
            table = table.sort_values(rank_by).reset_index(drop=True)
            table.to_csv(self.metrics_dir / "summary.csv", index=False)
        return table
