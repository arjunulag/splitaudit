"""Train/test splits: scaffold split and random split."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def scaffold_split(scaffolds, test_frac=0.2):
    """Deterministic Bemis-Murcko scaffold split.

    Groups molecules by scaffold, sorts groups from largest to smallest, and
    fills the training set first, so the rare scaffolds land in the test set.
    This is the split used by MoleculeNet-style benchmarks.
    Returns (train_idx, test_idx).
    """
    groups = defaultdict(list)
    for i, scaffold in enumerate(scaffolds):
        groups[scaffold].append(i)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))

    n_total = len(scaffolds)
    n_train = n_total - int(round(test_frac * n_total))
    train, test = [], []
    for group in ordered:
        if len(train) + len(group) <= n_train:
            train.extend(group)
        else:
            test.extend(group)
    return sorted(train), sorted(test)


def series_split(n, series, every=3):
    """Hold out whole chemical series.

    `series` is a list of index lists, each one a cluster of similar molecules.
    Every `every`-th series becomes the test set; everything else in the dataset
    is training data. This matches the "rank molecules inside a series the model
    has not seen" use case. Returns (train_idx, test_idx, held_out_series), where
    held_out_series lists the test-set positions of each held-out series.
    """
    held_out = [series[i] for i in range(0, len(series), every)]
    test = sorted(i for group in held_out for i in group)
    position = {idx: pos for pos, idx in enumerate(test)}
    train = [i for i in range(n) if i not in position]
    groups = [[position[i] for i in group] for group in held_out]
    return train, test, groups


def random_split(n, test_frac=0.2, seed=0):
    """Random split with a fixed seed. Returns (train_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_test = int(round(test_frac * n))
    test = sorted(int(i) for i in order[:n_test])
    train = sorted(int(i) for i in order[n_test:])
    return train, test
