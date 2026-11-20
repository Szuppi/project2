from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
LOGS_DIR = REPO_ROOT / "logs"

FEATURE_CACHE_DIR = LOGS_DIR / "experiments" / "feature_cache"
PREDICTION_CACHE_DIR = LOGS_DIR / "experiments" / "prediction_cache"
SWEEP_OUTPUT_DIR = LOGS_DIR / "sweep_outputs"
METRICS_DIR = LOGS_DIR / "metrics_scores"
