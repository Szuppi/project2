"""Output folder and progress log of a script: logs/sweep_outputs/<name>/ and its sweep.log."""

import logging

from codebase.paths import SWEEP_OUTPUT_DIR


class Sweep:
    def __init__(self, name: str):
        self.name = name
        self.output_dir = SWEEP_OUTPUT_DIR / name
        self.output_dir.mkdir(parents=True, exist_ok=True)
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
