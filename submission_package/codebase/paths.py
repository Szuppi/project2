import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
# ML4G_LOGS_DIR redirects all outputs and caches, e.g. to an empty folder for a run from scratch
LOGS_DIR = Path(os.environ.get("ML4G_LOGS_DIR", REPO_ROOT / "logs"))

FEATURE_CACHE_DIR = LOGS_DIR / "experiments" / "feature_cache"
PREDICTION_CACHE_DIR = LOGS_DIR / "experiments" / "prediction_cache"
SWEEP_OUTPUT_DIR = LOGS_DIR / "sweep_outputs"
METRICS_DIR = LOGS_DIR / "metrics_scores"
