import numpy as np

from codebase.features.composition_shift import remove_composition_shift, type_means
from codebase.features.io import CELL_TYPES
from codebase.models.annotation.adapted_logreg import pseudo_label_rows

T, NK, MYO = (CELL_TYPES.index(name) for name in ("T_cells", "NK_cells", "Myofibroblasts"))


def test_composition_shift_keeps_explained_means_and_removes_the_rest():
    labels = np.array([0, 0, 1, 1, 0, 1])
    features = np.array([[0.0], [0.0], [4.0], [4.0], [1.0], [5.0]], dtype=np.float32)
    groups = np.array(["a", "a", "a", "a", "b", "b"])
    composition = np.eye(len(CELL_TYPES))[labels]
    means = type_means(features[:4], labels[:4])
    corrected = remove_composition_shift(features, groups, composition, means, gamma=1.0)
    assert np.allclose(corrected[:4], features[:4])
    assert np.allclose(corrected[4:], features[4:] - 1.0)
    half = remove_composition_shift(features, groups, composition, means, gamma=0.5)
    assert np.allclose(half[4:], features[4:] - 0.5)


def test_pseudo_label_rows_follow_threshold_and_weight():
    probs = np.zeros((3, len(CELL_TYPES)))
    probs[0, [T, NK]] = [0.9, 0.1]
    probs[1, [T, NK]] = [0.6, 0.4]
    probs[2, MYO] = 1.0
    cells, classes, weights = pseudo_label_rows(probs, 0.8, 0.5, 1e-3)
    assert cells.tolist() == [0, 0, 2]
    assert classes.tolist() == [T, NK, MYO]
    assert np.allclose(weights, [0.45, 0.05, 0.5])
