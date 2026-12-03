"""Own-sample W-CLS with gene weights and a correction learned from simulated pseudobulks.

For each set of labelled training samples (a CV training fold, or all
training samples for the test set):

1. the W-CLS deconvolver (gene bias, residual variances) is fit on the
   labelled training bulks, as in `pipeline.py`;
2. pseudobulks are simulated around every training sample;
3. they are deconvolved exactly like a real bulk would be: own-sample
   signature weighted by the out-of-fold predicted cell probabilities and the
   predicted composition as p0, so annotation errors enter the simulation;
4. optionally the inverse-variance gene weights are re-estimated from the
   simulated residuals (`weights_from="simulation"`), which include the
   signature error caused by misannotated cells;
5. optionally a ridge correction is trained on the simulated estimates and
   applied to the real target bulks.

The out-of-fold cell probabilities of a training sample come from a model
that was trained on the other patients, including the held-out one, so the
held-out patient's labels influence the simulations indirectly. This is the
same pooled out-of-fold approximation used for the temperatures and blend
weights (nested CV was not used).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import Fold
from codebase.experiments.pipeline import BulkModelConfig, signature_weights
from codebase.features.io import CELL_TYPES, BulkData, SingleCellData
from codebase.features.signature import residual_variance, sample_signature
from codebase.models.deconvolution.correction import CorrectionConfig, RidgeCorrector
from codebase.models.deconvolution.simulation import PseudobulkSimulator, SimulationConfig
from codebase.models.deconvolution.wcls import SignatureDeconvolver

WEIGHT_SOURCES = ("real", "simulation")


@dataclass
class ResidualModelConfig:
    bulk: BulkModelConfig = field(default_factory=BulkModelConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    weights_from: str = "real"
    correct: bool = True  # train the ridge correction (the plain estimate stays available)
    correction: CorrectionConfig = field(default_factory=CorrectionConfig)


class SimulationCorrectedDeconvolver:
    def __init__(self, config: ResidualModelConfig):
        if config.weights_from not in WEIGHT_SOURCES:
            raise ValueError(f"unknown weight source {config.weights_from!r}")
        self.config = config

    def fit(
        self, train_sc: SingleCellData, train_cells: np.ndarray, train_bulk: BulkData
    ) -> "SimulationCorrectedDeconvolver":
        bulk_config = self.config.bulk
        self.deconvolver_ = SignatureDeconvolver(bulk_config.signature_source).fit(
            train_sc, train_bulk
        )
        self.simulator_ = PseudobulkSimulator(self.config.simulation).fit(
            train_sc, train_bulk, self.deconvolver_.training_signatures_, self.deconvolver_.bias_
        )

        weights = signature_weights(train_cells, bulk_config.signature_temperature)
        simulated, predicted_signatures = [], {}
        for sample in sorted(set(train_sc.samples)):
            sims = self.simulator_.simulate(train_sc, sample, _sample_index(sample))
            simulated.append(sims)
            signature = sample_signature(train_sc, sample, weights)
            predicted_signatures.update({bulk_id: signature for bulk_id in sims.metadata.index})
        sims = BulkData(
            pd.concat([s.counts for s in simulated], axis=1),
            pd.concat([s.metadata for s in simulated]),
            pd.concat([s.proportions for s in simulated]),
        )
        self.simulated_ = sims

        self.residual_var_ = None
        if self.config.weights_from == "simulation":
            self.residual_var_ = residual_variance(
                sims, sims.metadata.index.tolist(), predicted_signatures, self.deconvolver_.bias_
            )

        prepared = self.deconvolver_.prepare(train_sc, train_cells, sims, weights)
        estimate = self._wcls(prepared)
        prior = np.vstack([prepared[bulk_id][2] for bulk_id in estimate.index])
        self.simulated_estimate_ = estimate
        self.corrector_ = None
        if self.config.correct:
            self.corrector_ = RidgeCorrector(self.config.correction).fit(
                estimate.to_numpy(),
                prior,
                sims.proportions.loc[estimate.index].to_numpy(),
                sims.metadata.loc[estimate.index, "sample"].to_numpy(),
            )
        return self

    def _wcls(self, prepared) -> pd.DataFrame:
        bulk_config = self.config.bulk
        return self.deconvolver_.predict(
            prepared,
            bulk_config.n_markers,
            bulk_config.fold_change,
            bulk_config.wcls,
            self.residual_var_,
        )

    def predict(
        self,
        target_sc: SingleCellData,
        target_cells: np.ndarray,
        target_bulk: BulkData,
        corrected: bool = True,
    ) -> pd.DataFrame:
        """Proportions of the target bulks; `corrected=False` returns the plain W-CLS estimate."""
        weights = signature_weights(target_cells, self.config.bulk.signature_temperature)
        prepared = self.deconvolver_.prepare(target_sc, target_cells, target_bulk, weights)
        estimate = self._wcls(prepared)
        if self.corrector_ is None or not corrected:
            return estimate
        prior = np.vstack([prepared[bulk_id][2] for bulk_id in estimate.index])
        corrected = self.corrector_.predict(estimate.to_numpy(), prior)
        return pd.DataFrame(corrected, index=estimate.index, columns=CELL_TYPES)


def _sample_index(sample: str) -> int:
    """A fold-independent integer for seeding the simulation of a sample ("s7" -> 7)."""
    return int(sample.lstrip("s"))


def deconvolve_out_of_fold(
    sc: SingleCellData,
    bulk: BulkData,
    folds: list[Fold],
    cells: np.ndarray,
    config: ResidualModelConfig,
) -> tuple[dict[bool, pd.DataFrame], dict[str, SimulationCorrectedDeconvolver]]:
    """Out-of-fold bulk proportions without (False) and with (True) the correction."""
    predictions, models = {False: [], True: []}, {}
    for fold in folds:
        val = fold.val_cells(sc)
        model = SimulationCorrectedDeconvolver(config).fit(
            sc.subset(~val), cells[~val], bulk.subset(fold.train_bulk_ids(bulk))
        )
        val_bulk = bulk.subset(fold.val_bulk_ids(bulk))
        for corrected, fold_predictions in predictions.items():
            fold_predictions.append(model.predict(sc.subset(val), cells[val], val_bulk, corrected))
        models[fold.name] = model
    return {key: pd.concat(value) for key, value in predictions.items()}, models


def score_bulk_predictions(
    sc: SingleCellData,
    bulk: BulkData,
    folds: list[Fold],
    cells: np.ndarray,
    bulk_pred: pd.DataFrame,
) -> tuple[dict[str, float], pd.DataFrame]:
    fold_scores = score_folds(cells, bulk_pred, sc, bulk, folds)
    return summarise_folds(fold_scores), fold_scores
