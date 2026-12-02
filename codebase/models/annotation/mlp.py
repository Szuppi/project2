"""A small multilayer perceptron on standardised log-CP10k HVGs (ACTINN-like).

Architecture 2000 -> 256 -> 128 -> 9 with ReLU and dropout, trained with Adam
and weight decay on the cross-entropy for a fixed number of epochs. Several
networks with different seeds are trained and their probabilities averaged.
Training runs on the CPU with deterministic algorithms and a fixed thread
count, so a fit is exactly reproducible. Neural classifiers stay well
calibrated under dataset shift in cell-type annotation (Engelmann et al.,
arXiv:2211.03793, 2022), and unlike scANVI the network sees the genes
directly, without a latent bottleneck; it is meant as an additional pool
member.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from codebase.features.cache import cells_fingerprint
from codebase.features.genes import GeneScaler, select_hvgs
from codebase.features.io import CELL_TYPES, SingleCellData
from codebase.features.normalise import log_cp10k


@dataclass
class MLPConfig:
    n_hvg: int = 2000
    hidden: tuple[int, ...] = (256, 128)
    dropout: float = 0.3
    weight_decay: float = 1e-4
    learning_rate: float = 1e-3
    batch_size: int = 256
    n_epochs: int = 30
    n_networks: int = 5
    n_threads: int = 8
    seed: int = 0


def build_network(n_inputs: int, hidden: tuple[int, ...], dropout: float) -> nn.Sequential:
    layers, width = [], n_inputs
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    layers.append(nn.Linear(width, len(CELL_TYPES)))
    return nn.Sequential(*layers)


class MLPAnnotator:
    def __init__(self, config: MLPConfig):
        self.config = config

    def _features(self, data: SingleCellData) -> torch.Tensor:
        normalised = log_cp10k(data.adata.X)[:, self.genes_]
        return torch.from_numpy(self.scaler_.transform(normalised))

    def _train_network(self, features: torch.Tensor, labels: torch.Tensor, seed: int):
        config = self.config
        torch.manual_seed(seed)
        network = build_network(features.shape[1], config.hidden, config.dropout)
        optimiser = torch.optim.Adam(
            network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        loss_function = nn.CrossEntropyLoss()
        order = torch.Generator().manual_seed(seed)
        network.train()
        for _ in range(config.n_epochs):
            for batch in torch.randperm(len(labels), generator=order).split(config.batch_size):
                optimiser.zero_grad()
                loss_function(network(features[batch]), labels[batch]).backward()
                optimiser.step()
        return network.eval()

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        torch.use_deterministic_algorithms(True)
        threads = torch.get_num_threads()
        torch.set_num_threads(self.config.n_threads)
        try:
            self.genes_ = select_hvgs(train.adata, self.config.n_hvg)
            fit_cells = cells_fingerprint(train.adata.obs_names) + f"_hvg{self.config.n_hvg}"
            selected = log_cp10k(train.adata.X)[:, self.genes_]
            self.scaler_ = GeneScaler().fit(selected, fit_cells)
            features = self._features(train)
            labels = torch.from_numpy(train.labels().astype(np.int64))
            target_features = self._features(target)

            probs = np.zeros((target.adata.n_obs, len(CELL_TYPES)))
            for member in range(self.config.n_networks):
                network = self._train_network(features, labels, self.config.seed + member)
                with torch.no_grad():
                    probs += torch.softmax(network(target_features), dim=1).double().numpy()
            return probs / self.config.n_networks
        finally:
            torch.set_num_threads(threads)
