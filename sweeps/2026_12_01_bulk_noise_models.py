"""Three models of the bulk noise for W-CLS, alone and in place of W-CLS in the bulk ensemble.

The cells are fixed to the s1 out-of-fold cells, so only the bulk term changes.
Each held-out patient's bulks are deconvolved by a model fit on the cells and
bulks of the other four patients. Every estimate is scored alone and

- <model>_in_ensemble: in place of the W-CLS member of the three-member bulk
  ensemble (ensemble + (estimate - W-CLS) / 3), or
- <model>_mean_with_ensemble: averaged 1 : 1 with the ensemble.

The reference rows wcls and ensemble are the two bulk models of
2026_11_27_bulk_members with the same cells.

1. Gene bias with bulk offsets (bias_<method>). The gene bias of W-CLS is the
   median log ratio of the training bulks to their pseudobulks. Here it is fit
   jointly with a depth factor per bulk: median_polish alternates gene and bulk
   medians of the log ratio for 20 rounds; poisson alternates the Poisson
   maximum-likelihood gene factor and bulk depth. The residual variances (the
   gene weights) are refit with the new bias.
2. Correlated residuals (gls_<mode>_<strength>). The weighted residuals of the
   training bulks (observed minus expected relative profile, true proportions)
   share directions. With their singular vectors V and eigenvalues e (scaled to
   mean one), the data and design are whitened by V diag((1 + s e)^-1/2 - 1) V'
   before the non-negative least squares, for strengths s = 0.1, 1, 10. mode
   bulk uses one residual per bulk, mode sample the mean residual of each
   single-cell sample. gls_<mode>_nested takes for each held-out patient the
   strength (0 included) with the lowest summed squared bulk error on inner
   leave-one-patient-out folds of the other four.
3. Within-type covariance (within_type_<strength>). The nuisance directions are
   the 24 leading eigenvectors of the expected within-type covariance of the
   target sample's cells (gene weighted, the s1 probabilities as soft labels),
   with eigenvalues in units of the average variance, and enter W-CLS as in 2.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from f1_submission import SubmissionConfig
from scipy.linalg import svd
from scipy.optimize import nnls
from scipy.sparse.linalg import LinearOperator, eigsh

from codebase.experiments.cell_pipeline import blend_out_of_fold
from codebase.experiments.cross_validation import score_folds, summarise_folds
from codebase.experiments.folds import leave_one_patient_out
from codebase.experiments.seed_screen import Downstream
from codebase.experiments.sweep import Sweep
from codebase.experiments.threads import pin_threads
from codebase.experiments.tnk_pipeline import ENSEMBLE_BULK_OOF, WCLS_BULK_OOF, read_bulk_table
from codebase.features.io import CELL_TYPES, load_bulk, load_single_cell
from codebase.features.signature import residual_variance
from codebase.models.deconvolution.wcls import (
    SignatureDeconvolver,
    WCLSConfig,
    deconvolve,
    gene_weights,
)

GLS_STRENGTHS = (0.0, 0.1, 1.0, 10.0)
WITHIN_TYPE_STRENGTHS = (0.1, 1.0, 10.0)
WITHIN_TYPE_RANK = 24


class PatientSets:
    """Deconvolvers fit on a set of training patients, applied to one target patient."""

    def __init__(self, sc, bulk, cells):
        self.sc, self.bulk, self.cells = sc, bulk, cells
        self.bulk_patient = bulk.metadata["patient"]
        self.patients = sorted(set(sc.patients))
        self._deconvolvers, self._prepared = {}, {}

    def bulks_of(self, patient: str) -> list[str]:
        return self.bulk_patient.index[self.bulk_patient == patient].tolist()

    def train_bulks(self, train: tuple) -> list[str]:
        return self.bulk_patient.index[self.bulk_patient.isin(train)].tolist()

    def deconvolver(self, train: tuple) -> SignatureDeconvolver:
        if train not in self._deconvolvers:
            cells = np.isin(self.sc.patients, train)
            self._deconvolvers[train] = SignatureDeconvolver("own_sample").fit(
                self.sc.subset(cells), self.bulk.subset(self.train_bulks(train))
            )
        return self._deconvolvers[train]

    def prepared(self, train: tuple, target: str) -> dict:
        """bulk id -> (counts, bias-corrected own-sample signature, prior) of the target's bulks."""
        if (train, target) not in self._prepared:
            cells = self.sc.patients == target
            self._prepared[train, target] = self.deconvolver(train).prepare(
                self.sc.subset(cells), self.cells[cells], self.bulk.subset(self.bulks_of(target))
            )
        return self._prepared[train, target]

    def others(self, patient: str, among=None) -> tuple:
        return tuple(p for p in (among or self.patients) if p != patient)


def learn_bias(counts: np.ndarray, expected: np.ndarray, method: str) -> np.ndarray:
    """Gene bias fit jointly with bulk offsets; counts and expected are genes x bulks."""
    expected = counts.sum(axis=0) * expected / expected.sum(axis=0)
    if method == "median_polish":
        log_ratio = np.log(counts + 1) - np.log(expected + 1)
        for _ in range(20):
            gene = np.median(log_ratio, axis=1, keepdims=True)
            offset = np.median(log_ratio - gene, axis=0)
            log_ratio -= offset
        return np.exp(np.median(log_ratio, axis=1))
    if method == "poisson":
        ratio = (counts.sum(axis=1) + 1) / (expected.sum(axis=1) + 1)
        for _ in range(20):
            depth = counts.sum(axis=0) / (ratio @ expected)
            ratio = (counts.sum(axis=1) + 1) / (expected @ depth + 1)
        return ratio
    raise ValueError(f"unknown method {method!r}")


def bias_out_of_fold(sets: PatientSets, folds, method: str) -> pd.DataFrame:
    sc, bulk = sets.sc, sets.bulk
    tables = []
    for fold in folds:
        train = sets.others(fold.name)
        deconvolver = sets.deconvolver(train)
        ids = sets.train_bulks(train)
        expected = np.column_stack(
            [deconvolver.training_signatures_[i] @ bulk.proportions.loc[i].to_numpy() for i in ids]
        )
        bias = learn_bias(bulk.counts[ids].to_numpy(dtype=float), expected, method)
        residual = residual_variance(bulk, ids, deconvolver.training_signatures_, bias)
        held = fold.val_cells(sc)
        prepared = deconvolver.prepare(
            sc.subset(held), sets.cells[held], bulk.subset(fold.val_bulk_ids(bulk))
        )
        prepared = {
            bulk_id: (y, signature / deconvolver.bias_[:, None] * bias[:, None], prior)
            for bulk_id, (y, signature, prior) in prepared.items()
        }
        tables.append(
            deconvolver.predict(
                prepared, None, None, WCLSConfig(weighting="inverse_variance"), residual
            )
        )
    return pd.concat(tables)[CELL_TYPES]


def residual_basis(sets: PatientSets, train: tuple, mode: str):
    """Gene weights, singular directions and scaled eigenvalues of the training residuals."""
    bulk = sets.bulk
    deconvolver = sets.deconvolver(train)
    weights = gene_weights("inverse_variance", deconvolver.residual_var_, deconvolver.residual_var_)
    residuals, samples = [], []
    for bulk_id in sets.train_bulks(train):
        observed = bulk.counts[bulk_id].to_numpy(dtype=float)
        signature = deconvolver.training_signatures_[bulk_id] * deconvolver.bias_[:, None]
        expected = signature @ bulk.proportions.loc[bulk_id].to_numpy()
        residuals.append(weights * (observed / observed.sum() - expected / expected.sum()))
        samples.append(bulk.metadata.loc[bulk_id, "sample"])
    residuals = np.asarray(residuals)
    if mode == "sample":
        residuals = np.stack(
            [residuals[np.asarray(samples) == s].mean(0) for s in sorted(set(samples))]
        )
    residuals -= residuals.mean(axis=0)
    _, singular, directions = svd(residuals, full_matrices=False)
    # Strength 1 gives an average direction unit variance.
    eigenvalues = singular**2
    eigenvalues /= eigenvalues.sum() / (len(eigenvalues) - 1)
    return weights, directions, eigenvalues


def whitened_solve(y, design, prior, directions, eigenvalues, strength):
    """NNLS fit after whitening data and design along `directions` (genes x k) by strength."""
    scale = (1 + strength * eigenvalues) ** -0.5 - 1
    whitened_y = y + directions @ (scale * (directions.T @ y))
    whitened_design = design + directions @ (scale[:, None] * (directions.T @ design))
    fitted, _ = nnls(whitened_design, whitened_y, maxiter=50 * len(prior))
    return fitted / fitted.sum() if fitted.sum() > 0 else prior


def gls_predictions(sets: PatientSets, train: tuple, target: str, mode: str) -> dict:
    weights, directions, eigenvalues = residual_basis(sets, train, mode)
    rows = {strength: {} for strength in GLS_STRENGTHS}
    for bulk_id, (observed, signature, prior) in sets.prepared(train, target).items():
        rows[0.0][bulk_id] = deconvolve(observed, signature, prior, 0.0, weights)
        y = weights * observed / observed.sum()
        design = weights[:, None] * signature / (signature @ prior).sum()
        for strength in GLS_STRENGTHS[1:]:
            rows[strength][bulk_id] = whitened_solve(
                y, design, prior, directions.T, eigenvalues, strength
            )
    return {
        strength: pd.DataFrame.from_dict(pred, orient="index", columns=CELL_TYPES)
        for strength, pred in rows.items()
    }


def squared_error(sets: PatientSets, pred: pd.DataFrame) -> float:
    return np.square(pred - sets.bulk.proportions.loc[pred.index]).to_numpy().sum()


def gls_out_of_fold(sets: PatientSets, mode: str, wcls: pd.DataFrame, log) -> dict:
    by_strength = {strength: [] for strength in GLS_STRENGTHS}
    nested, chosen = [], {}
    for target in sets.patients:
        train = sets.others(target)
        outer = gls_predictions(sets, train, target, mode)
        np.testing.assert_allclose(outer[0.0], wcls.loc[sets.bulks_of(target)], atol=1e-12, rtol=0)
        loss = dict.fromkeys(GLS_STRENGTHS, 0.0)
        for inner in train:
            for strength, pred in gls_predictions(
                sets, sets.others(inner, train), inner, mode
            ).items():
                loss[strength] += squared_error(sets, pred)
        chosen[target] = min(GLS_STRENGTHS, key=loss.get)
        nested.append(outer[chosen[target]])
        for strength, pred in outer.items():
            by_strength[strength].append(pred)
    log(f"gls {mode}: nested strengths {chosen}")
    tables = {s: pd.concat(preds) for s, preds in by_strength.items() if s > 0}
    tables["nested"] = pd.concat(nested)
    return tables


def covariance_basis(x, signature, prior, gene_scale):
    """Leading eigenvectors of the diagonally weighted expected within-type covariance."""
    diagonal = x.multiply(x).mean(axis=0).A1 * gene_scale**2
    means = gene_scale[:, None] * signature * np.sqrt(prior)[None, :]
    trace = diagonal.sum() - np.square(means).sum()

    def product(vector):
        projected = x @ (gene_scale * vector)
        return gene_scale * (x.T @ projected) / x.shape[0] - means @ (means.T @ vector)

    covariance = LinearOperator((x.shape[1], x.shape[1]), matvec=product, dtype=np.float64)
    v0 = np.random.default_rng(0).normal(size=x.shape[1])
    eigenvalues, directions = eigsh(covariance, k=WITHIN_TYPE_RANK, which="LA", v0=v0)
    return eigenvalues / (trace / x.shape[1]), directions


def within_type_out_of_fold(sets: PatientSets, wcls: pd.DataFrame) -> dict:
    sc, bulk = sets.sc, sets.bulk
    predictions = {strength: {} for strength in WITHIN_TYPE_STRENGTHS}
    for target in sets.patients:
        train = sets.others(target)
        deconvolver = sets.deconvolver(train)
        weights = gene_weights(
            "inverse_variance", deconvolver.residual_var_, deconvolver.residual_var_
        )
        data = sets.prepared(train, target)
        ids = sets.bulks_of(target)
        for sample in sorted(bulk.metadata.loc[ids, "sample"].unique()):
            sample_ids = [i for i in ids if bulk.metadata.at[i, "sample"] == sample]
            x = sc.adata.X[sc.samples == sample].astype(np.float64)
            _, signature, prior = data[sample_ids[0]]
            eigenvalues, directions = covariance_basis(
                x, signature / deconvolver.bias_[:, None], prior, weights * deconvolver.bias_
            )
            for bulk_id in sample_ids:
                y = weights * data[bulk_id][0] / data[bulk_id][0].sum()
                design = weights[:, None] * signature / (signature @ prior).sum()
                original = whitened_solve(y, design, prior, directions, eigenvalues, 0)
                np.testing.assert_allclose(original, wcls.loc[bulk_id], rtol=0, atol=1e-12)
                for strength in WITHIN_TYPE_STRENGTHS:
                    predictions[strength][bulk_id] = whitened_solve(
                        y, design, prior, directions, eigenvalues, strength
                    )
    return {
        strength: pd.DataFrame.from_dict(rows, orient="index", columns=CELL_TYPES)
        for strength, rows in predictions.items()
    }


def main() -> None:
    # the thread count of the run in logs/ (see threads.py)
    pin_threads(2)
    sweep = Sweep(Path(__file__).stem)
    config = SubmissionConfig()
    sc, bulk = load_single_cell("train"), load_bulk("train")
    folds = leave_one_patient_out(sc)
    base, _ = blend_out_of_fold(config.blend, sc, folds, sweep.log.info)
    cells = Downstream(config, sc, folds)(base)
    sets = PatientSets(sc, bulk, cells)
    wcls, ensemble = read_bulk_table(WCLS_BULK_OOF), read_bulk_table(ENSEMBLE_BULK_OOF)

    def record(label: str, settings: dict, prediction: pd.DataFrame) -> None:
        fold_scores = score_folds(cells, prediction, sc, bulk, folds)
        metrics = summarise_folds(fold_scores)
        sweep.record(label, settings, metrics, fold_scores)
        sweep.log.info(
            f"{label}: S {metrics['S_pooled']!r}, bulk term {metrics['bulk_term_pooled']!r}"
        )

    def record_in_ensemble(label: str, settings: dict, estimate: pd.DataFrame) -> None:
        record(label, settings | {"use": "alone"}, estimate)
        updated = ensemble + (estimate - wcls) / 3
        if np.min(updated.to_numpy()) < -1e-10:
            raise ValueError(f"{label} in the ensemble has negative proportions")
        record(f"{label}_in_ensemble", settings | {"use": "in_ensemble"}, updated)

    record("wcls", {"model": "wcls", "use": "alone"}, wcls)
    record("ensemble", {"model": "ensemble", "use": "alone"}, ensemble)

    for method in ("median_polish", "poisson"):
        estimate = bias_out_of_fold(sets, folds, method)
        record_in_ensemble(f"bias_{method}", {"model": "bias", "method": method}, estimate)

    for mode in ("bulk", "sample"):
        for strength, estimate in gls_out_of_fold(sets, mode, wcls, sweep.log.info).items():
            label = f"gls_{mode}_{strength}"
            settings = {"model": "gls", "mode": mode, "strength": str(strength)}
            record(label, settings | {"use": "alone"}, estimate)
            record(
                f"{label}_mean_with_ensemble",
                settings | {"use": "mean_with_ensemble"},
                (estimate + ensemble) / 2,
            )

    for strength, estimate in within_type_out_of_fold(sets, wcls).items():
        settings = {"model": "within_type", "strength": strength}
        record_in_ensemble(f"within_type_{strength}", settings, estimate)
    sweep.summary()


if __name__ == "__main__":
    main()
