# splitaudit

A small audit of two public molecular property benchmarks: how much of the test set is near-duplicates of the training set, and what the score looks like once those near-duplicates are gone.

## Why I built this

I kept reading that machine learning models are good at predicting molecular properties, and also that medicinal chemists often don't find the predictions useful inside a single project. Those two things can both be true if the benchmarks are easier than the real task. I wanted to check that myself with a measurement instead of an opinion, so I took two public datasets, ran the standard splits, and measured how close each test molecule is to the training set. I work mostly in cancer genomics, where a model that looks strong on a pooled cohort can fall apart inside one patient group, so this felt familiar.

## What it does

1. Loads two public datasets: MoleculeNet Lipophilicity (4,200 ChEMBL logD7.4 values) and ESOL (1,128 measured aqueous solubilities).
2. Builds three splits: a Bemis-Murcko scaffold split, a random split, and a split that holds out whole chemical series.
3. For every test molecule, measures the highest ECFP4 Tanimoto similarity to any training molecule.
4. Trains a baseline model (count Morgan fingerprints, radius 3, into an RBF support vector regressor) and scores it with Spearman correlation.
5. Drops every training molecule within Tanimoto 0.5 of any test molecule, retrains on what is left, and scores again.
6. Scores the held-out series two ways: pooled over all the molecules, and averaged inside each series.

Step 5 is the filter argued for in public work on ADME benchmarks: fix the test set, then remove training data that is too close to it. Step 6 is there because ranking molecules inside one series is the question a chemist actually asks.

## Results

From one run of `scripts/run_audit.py`. The full output is in `results/audit.json`, and `site/index.html` is generated from it.

### Lipophilicity (4,200 molecules, 2,444 scaffolds)

| Split | Test molecules with a train neighbour at Tanimoto >= 0.5 | >= 0.9 | Spearman | Spearman after the filter |
|---|---|---|---|---|
| Scaffold | 54.3% | 5.1% | 0.747 | 0.620 |
| Random | 73.9% | 6.5% | 0.818 | 0.630 |
| Series held out | 72.6% | 0.0% | 0.818 | 0.724 |

### ESOL (1,128 molecules, 269 scaffolds)

| Split | Test molecules with a train neighbour at Tanimoto >= 0.5 | >= 0.9 | Spearman | Spearman after the filter |
|---|---|---|---|---|
| Scaffold | 19.9% | 2.2% | 0.830 | 0.816 |
| Random | 65.5% | 6.2% | 0.946 | 0.915 |
| Series held out | 82.1% | 0.0% | 0.952 | 0.919 |

### The result that surprised me

On Lipophilicity, the scaffold split is doing less work than I expected. Going from a random split to a scaffold split costs the model 0.07 Spearman (0.818 to 0.747). Removing the near-duplicate training molecules from that same scaffold split costs another 0.13 (0.747 to 0.620). So most of the easy similarity survives the scaffold split: a different scaffold is not the same thing as different chemistry, because a changed ring or a swapped linker keeps most of the fingerprint bits.

### Ranking inside a series

With whole series held out on Lipophilicity, the pooled Spearman is 0.818, but the average Spearman *inside* a series is 0.612 across 21 series, and one series of 11 molecules comes out at -0.09. The pooled number is partly measuring the model's ability to tell a greasy series from a polar one, which a chemist inside one series already knows. On ESOL the gap is smaller: 0.952 pooled against 0.856 inside 5 series.

## Honest limitations

- One baseline model, two datasets. This says nothing about which published method is best.
- Butina clusters are a stand-in for drug-program series. A real series comes with one assay protocol and a timeline, and this has neither.
- The similarity filter also shrinks the training set (3,360 to 1,903 molecules on the Lipophilicity scaffold split), so part of each drop is less data rather than less leakage. The dropped counts are reported next to every score so the two effects can be weighed.
- Spearman inside a series of 10 to 40 molecules is noisy, and no confidence intervals are computed.
- Everything ran on one laptop, single-threaded. Full run: about 70 seconds for Lipophilicity and 5 seconds for ESOL.

## How to run it

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # or .venv/bin/python on macOS and Linux

# download the two public CSVs into data/
python scripts/fetch_data.py

python -m pytest             # 15 tests
python scripts/run_audit.py  # writes results/audit.json
python scripts/make_report.py  # writes site/index.html
```

## Data and privacy

Both datasets are public and contain no personal data. `scripts/fetch_data.py` downloads them from the MoleculeNet mirror; the URLs are in `splitaudit/data.py`. No API keys, no accounts, nothing is uploaded anywhere.
