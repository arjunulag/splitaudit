"""Leakage measurement, cluster grouping and stratified metrics."""

from __future__ import annotations

import numpy as np
from rdkit.ML.Cluster import Butina
from scipy.stats import spearmanr

from .chem import similarity_matrix_rows


def nearest_train_similarity(test_fps, train_fps) -> np.ndarray:
    """For each test molecule, its highest Tanimoto similarity to any train molecule."""
    train_fps = list(train_fps)
    if not train_fps:
        return np.zeros(len(list(test_fps)))
    return np.array([row.max() for row in similarity_matrix_rows(test_fps, train_fps)])


def leakage_fractions(nearest, thresholds=(0.5, 0.7, 0.9)) -> dict:
    """Fraction of test molecules with a train neighbour at or above each threshold."""
    nearest = np.asarray(nearest)
    return {
        str(t): float((nearest >= t).mean()) if nearest.size else 0.0 for t in thresholds
    }


def train_indices_without_leakage(train_fps, test_fps, threshold=0.5) -> list[int]:
    """Training indices whose similarity to every test molecule is below the threshold.

    This is the filter the Inductive Bio benchmark post argues for: the test set
    is fixed, and any training molecule too similar to a test molecule is dropped.
    """
    test_fps = list(test_fps)
    keep = []
    for i, row in enumerate(similarity_matrix_rows(train_fps, test_fps)):
        if row.max(initial=0.0) < threshold:
            keep.append(i)
    return keep


def butina_clusters(fps, cutoff=0.4) -> list[list[int]]:
    """Butina clustering on Tanimoto distance. cutoff is a distance, not a similarity."""
    fps = list(fps)
    n = len(fps)
    dists = []
    for i, row in enumerate(similarity_matrix_rows(fps, fps)):
        dists.extend((1.0 - row[:i]).tolist())
    clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    return [list(c) for c in clusters]


def pooled_spearman(y_true, y_pred) -> float:
    """Spearman correlation over all molecules at once."""
    if len(y_true) < 3:
        return float("nan")
    return float(spearmanr(y_true, y_pred).statistic)


def stratified_spearman(y_true, y_pred, groups, min_size=10):
    """Mean of the within-group Spearman correlations.

    groups is a list of index lists. Groups smaller than min_size are skipped,
    because a correlation over a handful of molecules is mostly noise.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    per_group = []
    for idx in groups:
        if len(idx) < min_size:
            continue
        rho = spearmanr(y_true[idx], y_pred[idx]).statistic
        if np.isfinite(rho):
            per_group.append(float(rho))
    if not per_group:
        return float("nan"), []
    return float(np.mean(per_group)), per_group
