"""scANVI classifier and fine-tuning options on seeds 0-2, on top of s1.

Each variant changes one option of the s1 scANVI (2000 HVGs, 30 latent
dimensions, classification ratio 50, MLP classifier, 30 fine-tuning epochs):
the weight of the classification loss (10, 100), a linear classifier, or 20,
60 or 100 fine-tuning epochs. The 100-epoch variant was added after seed 0,
where 60 epochs were better and 20 worse than the default, so its selection
is not independent of those results.

Each seed is scored as a one-seed pipeline with s1's downstream steps, paired
with the default of the same seed, as it is and with P7's endothelial cells
kept at the default's predictions (`_p7ref`). A variant goes on to more seeds
only if `paired_gains` escalates it in both versions (mean gain >= 0.001, at
least two of three seeds better, better without P7). All variants are run
seed by seed, so every variant has the same seeds if the sweep is stopped.
"""

from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

from f1_submission import SubmissionConfig

from codebase.experiments.cross_validation import calibrate_out_of_fold, out_of_fold_predictions
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.pipeline import score_pipeline
from codebase.experiments.seed_screen import (
    Downstream,
    blended,
    paired_gains,
    screen_scores,
    with_reference_p7_endothelial,
)
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.features.io import load_bulk, load_single_cell
from codebase.models.annotation.logreg import LogRegAnnotator
from codebase.models.annotation.scanvi import ScanviAnnotator, ScanviConfig

CONFIG = SubmissionConfig()
BASE = ScanviConfig(n_hvg=2000, n_latent=30)
VARIANTS = {
    "default": BASE,
    "ratio10": replace(BASE, classification_ratio=10),
    "ratio100": replace(BASE, classification_ratio=100),
    "linear": replace(BASE, linear_classifier=True),
    "epochs60": replace(BASE, scanvi_epochs=60),
    "epochs20": replace(BASE, scanvi_epochs=20),
    "epochs100": replace(BASE, scanvi_epochs=100),
}
SEEDS = [0, 1, 2]


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(10)
    sweep = Sweep(Path(__file__).stem)
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    labels = sc.labels()
    downstream = Downstream(CONFIG, sc, folds)
    weight = CONFIG.blend.scanvi_weight
    logreg = CONFIG.blend.logreg
    logreg_oof = out_of_fold_predictions(
        "logreg", partial(LogRegAnnotator, logreg), asdict(logreg), sc, folds, logreg.seed
    )
    logreg_cells, _ = calibrate_out_of_fold(logreg_oof, sc, "none")

    for n_done, seed in enumerate(SEEDS, start=1):
        for variant, base in VARIANTS.items():
            config = replace(base, seed=seed)
            sweep.log.info(f"{variant}, seed {seed}")
            oof = out_of_fold_predictions(
                "scanvi",
                partial(ScanviAnnotator, config),
                asdict(config),
                sc,
                folds,
                seed,
                sweep.log.info,
            )
            scanvi_cells, _ = calibrate_out_of_fold(oof, sc, "none")
            cells = downstream(blended([scanvi_cells, logreg_cells], [weight, 1 - weight], labels))
            if variant == "default":
                reference = cells
            versions = {"": cells, "_p7ref": with_reference_p7_endothelial(cells, reference, sc)}
            for suffix, scored in versions.items():
                label = f"{variant}_seed{seed}{suffix}"
                metrics, fold_scores, _ = score_pipeline(sc, bulk, folds, scored, CONFIG.bulk)
                metrics.update(screen_scores(fold_scores))
                sweep.record(label, {**asdict(config), "variant": variant}, metrics, fold_scores)
                sweep.log.info(
                    f"{label}: S {metrics['S_pooled']:.5f} "
                    f"w/o P7 {metrics['S_pooled_without_P7']:.5f}"
                )
        for suffix in ["", "_p7ref"]:
            pairs = {
                v: [(f"{v}_seed{s}{suffix}", f"default_seed{s}") for s in SEEDS[:n_done]]
                for v in VARIANTS
                if v != "default"
            }
            table = paired_gains(sweep.metrics_dir, pairs)
            table.to_csv(sweep.output_dir / f"paired{suffix}.csv", index=False)
            sweep.log.info(f"{n_done} seeds, paired with the default{suffix}:\n{table.to_string()}")


if __name__ == "__main__":
    main()
