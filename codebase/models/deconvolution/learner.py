"""A direct learner of bulk proportions (Scaden-style MLP on simulated pseudobulks).

Pseudobulks are simulated as in PseudobulkSimulator (Dirichlet proportions
around the sample's composition, cell and read counts from the labelled
bulks, the fold's gene bias, Gamma-Poisson reads), from two sources:

- the labelled training samples, with their true labels;
- the target samples (the bulks to predict belong to them), with cells typed
  by the argmax of their predicted probabilities and each pseudobulk labelled
  with the mean predicted probability of the cells drawn into it. This is
  what is known at test time: the cells of the test sample, but not their
  labels.

With `bias_jitter` > 0 the gene bias of every pseudobulk is multiplied by
exp(bias_jitter * z * sd_g), z standard normal per gene, sd_g the spread of
the log bulk / single-cell ratio over the labelled bulks, so that the network
does not rely on genes whose single-cell -> bulk relation is unstable.

Input features: log1p(CPM), standardised per profile. An MLP with softmax
output is trained with the Brier (squared error) loss for each seed, and the
seeds' predictions are averaged. With `replicates` r > 1 the whole procedure
is repeated with simulation seeds simulation_seed + i and network seeds
shifted by i * len(seeds) (i < r), and all networks are averaged.
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from codebase.features.io import CELL_TYPES, BulkData, SingleCellData
from codebase.models.deconvolution.simulation import PseudobulkSimulator, SimulationConfig
from codebase.models.deconvolution.wcls import SignatureDeconvolver

N_TYPES = len(CELL_TYPES)


@dataclass
class LearnerConfig:
    n_per_sample: int = 3000
    epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 1e-4
    hidden: tuple[int, ...] = (512, 256, 128)
    dropout: float = 0.1
    seeds: tuple[int, ...] = (0, 1, 2)
    bias_jitter: float = 0.5
    simulation_seed: int = 0
    replicates: int = 1


def sample_index(sample: str) -> int:
    return int(sample[1:])


def bias_spread(bulk: BulkData, signatures: dict[str, np.ndarray]) -> np.ndarray:
    """Per-gene SD over the labelled bulks of log((y + 1) / (expected + 1)), expected without bias."""
    log_ratios = []
    for bulk_id in bulk.metadata.index:
        observed = bulk.counts[bulk_id].to_numpy(dtype=float)
        expected = signatures[bulk_id] @ bulk.proportions.loc[bulk_id].to_numpy()
        log_ratios.append(np.log((observed + 1) / (expected / expected.sum() * observed.sum() + 1)))
    return np.std(log_ratios, axis=0)


class PseudobulkLearner:
    def __init__(self, config: LearnerConfig):
        self.config = config

    def fit(
        self,
        train_sc: SingleCellData,
        train_bulk: BulkData,
        deconvolver: SignatureDeconvolver,
        target_sc: SingleCellData,
        target_probs: np.ndarray,
    ) -> "PseudobulkLearner":
        """`deconvolver` is the own-sample SignatureDeconvolver fit on the same training data."""
        import torch

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        self.device_ = "cuda" if torch.cuda.is_available() else "cpu"
        simulator = PseudobulkSimulator(SimulationConfig()).fit(
            train_sc, train_bulk, deconvolver.training_signatures_, deconvolver.bias_
        )
        spread = bias_spread(train_bulk, deconvolver.training_signatures_)
        train_samples = sorted(set(train_sc.samples), key=sample_index)
        target_samples = sorted(set(target_sc.samples), key=sample_index)
        labels = train_sc.labels()
        self.networks_ = []
        for replicate in range(self.config.replicates):
            simulation_seed = self.config.simulation_seed + replicate
            rng = np.random.default_rng(
                [simulation_seed]
                + [sample_index(s) for s in train_samples]
                + [1000]
                + [sample_index(s) for s in target_samples]
            )
            torch.manual_seed(simulation_seed)
            features, targets = [], []
            for data, samples, typed, soft in [
                (train_sc, train_samples, labels, np.eye(N_TYPES)[labels]),
                (target_sc, target_samples, target_probs.argmax(axis=1), target_probs),
            ]:
                for sample in samples:
                    mask = data.samples == sample
                    counts, target = self._simulate(
                        simulator, spread, data, mask, typed[mask], soft[mask], rng
                    )
                    features.append(self._features(counts))
                    targets.append(target)
            x, y = torch.cat(features), torch.cat(targets)
            shift = replicate * len(self.config.seeds)
            self.networks_ += [self._train(x, y, seed + shift) for seed in self.config.seeds]
        return self

    def predict(self, bulk: BulkData) -> pd.DataFrame:
        import torch

        ids = bulk.metadata.index.tolist()
        counts = torch.from_numpy(bulk.counts[ids].to_numpy(np.float32).T).to(self.device_)
        x = self._features(counts)
        with torch.no_grad():
            predictions = [network(x).cpu().numpy() for network in self.networks_]
        return pd.DataFrame(np.mean(predictions, axis=0), index=ids, columns=CELL_TYPES)

    def _simulate(self, simulator, spread, data, mask, typed, soft, rng):
        import torch

        device, n = self.device_, self.config.n_per_sample
        cells = torch.from_numpy(np.asarray(data.adata.X[mask].todense(), dtype=np.float32))
        cells = cells.to(device)
        groups = [np.flatnonzero(typed == t) for t in range(N_TYPES)]
        composition = np.array([len(g) for g in groups]) / len(typed)
        present = composition > 0
        draws = np.zeros((n, len(typed)), dtype=np.float32)
        for i in range(n):
            p = np.zeros(N_TYPES)
            p[present] = rng.dirichlet(simulator.alpha_ * np.maximum(composition[present], 1e-3))
            n_cells = rng.integers(simulator.cell_counts_.min(), simulator.cell_counts_.max() + 1)
            for t, k in enumerate(rng.multinomial(n_cells, p)):
                if k:
                    np.add.at(draws[i], rng.choice(groups[t], size=k), 1.0)
        draws = torch.from_numpy(draws).to(device)
        target = (draws @ torch.from_numpy(soft.astype(np.float32)).to(device)) / draws.sum(
            1, keepdim=True
        )
        bias = torch.from_numpy(simulator.bias_.astype(np.float32)).to(device)
        expected = (draws @ cells) * bias
        if self.config.bias_jitter > 0:
            z = torch.from_numpy(rng.standard_normal((n, len(bias))).astype(np.float32)).to(device)
            sd = torch.from_numpy(spread.astype(np.float32)).to(device)
            expected = expected * torch.exp(self.config.bias_jitter * z * sd)
        depth = rng.uniform(simulator.depths_.min(), simulator.depths_.max(), n)
        depth = torch.from_numpy(depth.astype(np.float32)).to(device)
        mean = expected / expected.sum(1, keepdim=True) * depth[:, None]
        phi = torch.from_numpy(simulator.dispersion_.astype(np.float32)).to(device)
        generator = torch.Generator(device=device).manual_seed(int(rng.integers(2**31)))
        noisy = phi > 0
        rate = mean.clone()
        shape = (1.0 / phi[noisy]).expand(n, -1).contiguous()
        rate[:, noisy] = torch._standard_gamma(shape) * mean[:, noisy] * phi[noisy]
        return torch.poisson(rate, generator=generator), target

    @staticmethod
    def _features(counts):
        import torch

        x = torch.log1p(counts / counts.sum(1, keepdim=True) * 1e6)
        return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)

    def _train(self, x, y, seed: int):
        import torch

        torch.manual_seed(seed)
        layers, width = [], x.shape[1]
        for hidden in self.config.hidden:
            layers += [
                torch.nn.Linear(width, hidden),
                torch.nn.ReLU(),
                torch.nn.Dropout(self.config.dropout),
            ]
            width = hidden
        layers += [torch.nn.Linear(width, N_TYPES), torch.nn.Softmax(dim=1)]
        network = torch.nn.Sequential(*layers).to(self.device_)
        optimiser = torch.optim.Adam(network.parameters(), lr=self.config.learning_rate)
        order_generator = torch.Generator(device="cpu").manual_seed(seed)
        for _ in range(self.config.epochs):
            network.train()
            order = torch.randperm(len(x), generator=order_generator).to(self.device_)
            for start in range(0, len(x), self.config.batch_size):
                batch = order[start : start + self.config.batch_size]
                loss = ((network(x[batch]) - y[batch]) ** 2).sum(1).mean()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
        network.eval()
        return network
