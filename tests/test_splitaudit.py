import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from splitaudit import audit, chem, model, splits  # noqa: E402

BENZENES = [
    "c1ccccc1C",
    "c1ccccc1CC",
    "c1ccccc1CCC",
    "c1ccccc1CCCC",
]
SUGARS = [
    "OCC1OC(O)C(O)C(O)C1O",
    "OCC1OC(O)C(O)C(O)C1OC",
]


def fps(smiles_list):
    return [chem.ecfp4_bits(chem.mol_from_smiles(s)) for s in smiles_list]


def test_murcko_scaffold_groups_a_series():
    scaffolds = {chem.murcko_scaffold(chem.mol_from_smiles(s)) for s in BENZENES}
    assert scaffolds == {"c1ccccc1"}


def test_murcko_scaffold_is_empty_for_acyclic():
    assert chem.murcko_scaffold(chem.mol_from_smiles("CCCCO")) == ""


def test_count_fingerprint_counts_repeats():
    single = chem.ecfp6_counts(chem.mol_from_smiles("CCO"))
    longer = chem.ecfp6_counts(chem.mol_from_smiles("CCCCCCO"))
    assert longer.sum() > single.sum()


def test_identical_molecules_have_similarity_one():
    a, b = fps(["c1ccccc1C", "Cc1ccccc1"])
    assert chem.max_similarity_to_set(a, [b]) == pytest.approx(1.0)


def test_unrelated_molecules_have_low_similarity():
    assert chem.max_similarity_to_set(fps(BENZENES)[0], fps(SUGARS)) < 0.2


def test_scaffold_split_keeps_a_scaffold_on_one_side():
    scaffolds = ["A"] * 8 + ["B"] * 2
    train, test = splits.scaffold_split(scaffolds, test_frac=0.2)
    assert sorted(train + test) == list(range(10))
    assert {scaffolds[i] for i in train}.isdisjoint({scaffolds[i] for i in test})
    assert len(test) == 2


def test_scaffold_split_puts_common_scaffolds_in_train():
    scaffolds = ["A"] * 6 + ["B"] * 3 + ["C"]
    train, test = splits.scaffold_split(scaffolds, test_frac=0.1)
    assert scaffolds[test[0]] == "C"


def test_random_split_is_deterministic_and_disjoint():
    a = splits.random_split(100, test_frac=0.25, seed=7)
    b = splits.random_split(100, test_frac=0.25, seed=7)
    assert a == b
    assert len(a[1]) == 25
    assert set(a[0]).isdisjoint(a[1])


def test_nearest_train_similarity_is_one_for_a_duplicate():
    train = fps(BENZENES)
    test = fps(["c1ccccc1C", "OCC1OC(O)C(O)C(O)C1O"])
    nearest = audit.nearest_train_similarity(test, train)
    assert nearest[0] == pytest.approx(1.0)
    assert nearest[1] < 0.2


def test_leakage_fractions_count_thresholds():
    out = audit.leakage_fractions(np.array([1.0, 0.6, 0.1, 0.1]))
    assert out["0.9"] == pytest.approx(0.25)
    assert out["0.5"] == pytest.approx(0.5)


def test_leakage_filter_drops_similar_training_molecules():
    train = fps(BENZENES + SUGARS)
    test = fps(["c1ccccc1C"])
    keep = audit.train_indices_without_leakage(train, test, threshold=0.5)
    assert 0 not in keep
    assert 4 in keep and 5 in keep


def test_butina_clusters_separate_two_chemotypes():
    """No cluster should mix the benzenes with the sugars."""
    clusters = audit.butina_clusters(fps(BENZENES + SUGARS), cutoff=0.6)
    assert sum(len(c) for c in clusters) == 6
    sugar_ids = {4, 5}
    for cluster in clusters:
        members = set(cluster)
        assert members <= sugar_ids or members.isdisjoint(sugar_ids)
    assert any(set(c) == sugar_ids for c in clusters)


def test_stratified_spearman_ignores_small_groups():
    y = np.arange(20, dtype=float)
    pred = y.copy()
    groups = [list(range(12)), list(range(12, 20))]
    mean, per_group = audit.stratified_spearman(y, pred, groups, min_size=10)
    assert len(per_group) == 1
    assert mean == pytest.approx(1.0)


def test_stratified_spearman_is_lower_when_groups_are_offset():
    """A model that only ranks groups, not molecules inside them, looks good pooled."""
    rng = np.random.default_rng(0)
    y, pred, groups = [], [], []
    for offset in (0.0, 10.0, 20.0):
        idx = []
        for _ in range(12):
            noise = rng.normal()
            idx.append(len(y))
            y.append(offset + noise)
            pred.append(offset - noise)
        groups.append(idx)
    pooled = audit.pooled_spearman(y, pred)
    strat, _ = audit.stratified_spearman(y, pred, groups, min_size=10)
    assert pooled > 0.7
    assert strat < 0.0


def test_model_learns_a_simple_trend():
    x = np.vstack([np.eye(4)[i % 4] for i in range(40)])
    y = x[:, 0] * 2.0 + x[:, 1] * 1.0
    pred = model.fit_predict(x, y, x)
    assert audit.pooled_spearman(y, pred) > 0.9
