"""Run the full audit on both datasets and write results/audit.json.

Two things get measured:

Part A, near-duplicate leakage. For the usual scaffold split and a random split,
how close is each test molecule to its nearest training molecule, and what
happens to the score when the training molecules that are too close get dropped.

Part B, series-held-out evaluation. Molecules are clustered into chemical series,
whole series are held out, and the pooled score is compared with the average
score inside each series.

Usage:
    python scripts/run_audit.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from splitaudit import audit, data, model, splits  # noqa: E402

TEST_FRAC = 0.2
LEAK_THRESHOLD = 0.5
MIN_SERIES_SIZE = 10
HOLD_OUT_EVERY = 3

# Butina distance cutoff for defining a series. Lower is tighter. ESOL is a much
# smaller and more diverse dataset, so it needs a looser cutoff to have any
# series of ten molecules at all.
SERIES_CUTOFF = {"lipophilicity": 0.4, "esol": 0.5}


def evaluate(ds, train_idx, test_idx, groups=None):
    """Train, predict, and score before and after the leakage filter."""
    train_fps = [ds.fps[i] for i in train_idx]
    test_fps = [ds.fps[i] for i in test_idx]
    y_test = ds.y[test_idx]

    nearest = audit.nearest_train_similarity(test_fps, train_fps)

    preds = model.fit_predict(
        ds.features[train_idx], ds.y[train_idx], ds.features[test_idx]
    )

    keep = audit.train_indices_without_leakage(train_fps, test_fps, LEAK_THRESHOLD)
    filtered_idx = [train_idx[i] for i in keep]
    preds_filtered = model.fit_predict(
        ds.features[filtered_idx], ds.y[filtered_idx], ds.features[test_idx]
    )

    out = {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "nearest_train_similarity_median": float(np.median(nearest)),
        "nearest_train_similarity_mean": float(nearest.mean()),
        "leakage_fractions": audit.leakage_fractions(nearest),
        "pooled_spearman": audit.pooled_spearman(y_test, preds),
        "n_train_after_filter": len(filtered_idx),
        "n_train_dropped_by_filter": len(train_idx) - len(filtered_idx),
        "pooled_spearman_after_filter": audit.pooled_spearman(y_test, preds_filtered),
    }

    if groups:
        strat, per_group = audit.stratified_spearman(
            y_test, preds, groups, min_size=MIN_SERIES_SIZE
        )
        strat_f, per_group_f = audit.stratified_spearman(
            y_test, preds_filtered, groups, min_size=MIN_SERIES_SIZE
        )
        out.update(
            {
                "n_groups": len(groups),
                "group_sizes": [len(g) for g in groups],
                "within_series_spearman": strat,
                "within_series_spearman_per_series": per_group,
                "within_series_spearman_after_filter": strat_f,
                "within_series_spearman_per_series_after_filter": per_group_f,
                "n_series_negative": int(sum(1 for r in per_group if r < 0)),
            }
        )
    return out


def main() -> None:
    out = {
        "settings": {
            "test_frac": TEST_FRAC,
            "leak_threshold_tanimoto": LEAK_THRESHOLD,
            "series_butina_distance_cutoff": SERIES_CUTOFF,
            "min_series_size": MIN_SERIES_SIZE,
            "hold_out_every_nth_series": HOLD_OUT_EVERY,
            "features": "count Morgan fingerprint, radius 3, 2048 bits",
            "similarity": "ECFP4 binary Tanimoto",
            "model": "SVR (RBF, C=10)",
        },
        "datasets": [],
    }

    for name in ("lipophilicity", "esol"):
        started = time.time()
        ds = data.load(name)
        print(f"{name}: {len(ds)} molecules, {len(set(ds.scaffolds))} scaffolds")

        entry = {
            "name": name,
            "label": ds.label,
            "source_url": data.DATASETS[name]["url"],
            "n_molecules": len(ds),
            "n_scaffolds": len(set(ds.scaffolds)),
            "splits": {},
        }

        # Part A: the two standard splits.
        train, test = splits.scaffold_split(ds.scaffolds, test_frac=TEST_FRAC)
        entry["splits"]["scaffold"] = evaluate(ds, train, test)
        train, test = splits.random_split(len(ds), test_frac=TEST_FRAC, seed=0)
        entry["splits"]["random"] = evaluate(ds, train, test)

        # Part B: held-out chemical series.
        clusters = audit.butina_clusters(ds.fps, cutoff=SERIES_CUTOFF[name])
        series = [c for c in clusters if len(c) >= MIN_SERIES_SIZE]
        entry["n_series_found"] = len(series)
        entry["n_molecules_in_series"] = int(sum(len(c) for c in series))
        train, test, groups = splits.series_split(
            len(ds), series, every=HOLD_OUT_EVERY
        )
        entry["splits"]["series_held_out"] = evaluate(ds, train, test, groups=groups)

        entry["runtime_seconds"] = round(time.time() - started, 1)
        out["datasets"].append(entry)

        for split_name, split in entry["splits"].items():
            line = (
                f"  {split_name}: pooled rho={split['pooled_spearman']:.3f}"
                f" | nearest-train sim median={split['nearest_train_similarity_median']:.2f}"
                f" | >=0.5 {split['leakage_fractions']['0.5']:.1%}"
                f" | after filter pooled={split['pooled_spearman_after_filter']:.3f}"
            )
            if "within_series_spearman" in split:
                line += (
                    f" | within-series={split['within_series_spearman']:.3f}"
                    f" ({split['n_groups']} series,"
                    f" {split['n_series_negative']} negative)"
                )
            print(line)

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {results_dir / 'audit.json'}")


if __name__ == "__main__":
    main()
