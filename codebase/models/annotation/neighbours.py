"""Pipeline C: neighbourhood-based annotation in the Harmony embedding.

- `KnnAnnotator`: cell-type distribution of the k nearest labelled training
  cells (a reference-based label transfer).
- `smooth_over_neighbours`: averages any model's probabilities over each
  target cell's k nearest *target* neighbours. Cells of one type form dense
  neighbourhoods, so averaging denoises individual cells whose few detected
  transcripts make their own prediction unreliable, without needing clusters.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors

from codebase.features.embedding import harmony_embedding
from codebase.features.io import CELL_TYPES, SingleCellData


@dataclass
class KnnConfig:
    n_neighbours: int = 30
    n_hvg: int = 2000
    n_pcs: int = 50
    seed: int = 0


class KnnAnnotator:
    transductive = True

    def __init__(self, config: KnnConfig):
        self.config = config

    def fit_predict(self, train: SingleCellData, target: SingleCellData) -> np.ndarray:
        train_emb, target_emb = harmony_embedding(
            train, target, self.config.n_hvg, self.config.n_pcs, self.config.seed
        )
        index = NearestNeighbors(n_neighbors=self.config.n_neighbours).fit(train_emb)
        _, neighbours = index.kneighbors(target_emb)
        labels = train.labels()[neighbours]
        counts = np.stack([(labels == t).sum(axis=1) for t in range(len(CELL_TYPES))], axis=1)
        return counts / self.config.n_neighbours


def smooth_over_neighbours(
    probs: np.ndarray, embedding: np.ndarray, n_neighbours: int, alpha: float
) -> np.ndarray:
    """(1 - alpha) * own prediction + alpha * mean prediction of the k nearest other cells."""
    index = NearestNeighbors(n_neighbors=n_neighbours + 1).fit(embedding)
    _, neighbours = index.kneighbors(embedding)
    neighbour_mean = probs[neighbours[:, 1:]].mean(axis=1)
    return (1 - alpha) * probs + alpha * neighbour_mean
