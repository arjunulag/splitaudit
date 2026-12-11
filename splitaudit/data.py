"""Loading the two public datasets and featurising them."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chem import ecfp4_bits, ecfp6_counts, mol_from_smiles, murcko_scaffold

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATASETS = {
    "lipophilicity": {
        "file": "Lipophilicity.csv",
        "smiles_col": "smiles",
        "target_col": "exp",
        "label": "Lipophilicity (ChEMBL logD7.4)",
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/Lipophilicity.csv",
    },
    "esol": {
        "file": "delaney-processed.csv",
        "smiles_col": "smiles",
        "target_col": "measured log solubility in mols per litre",
        "label": "ESOL (measured aqueous solubility)",
        "url": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/delaney-processed.csv",
    },
}


@dataclass
class Dataset:
    name: str
    label: str
    smiles: list[str]
    y: np.ndarray
    features: np.ndarray
    fps: list
    scaffolds: list[str]

    def __len__(self) -> int:
        return len(self.smiles)


def load(name: str, data_dir: Path | None = None) -> Dataset:
    """Read one dataset from disk and compute fingerprints and scaffolds."""
    spec = DATASETS[name]
    path = (data_dir or DATA_DIR) / spec["file"]
    smiles, y = [], []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            smiles.append(row[spec["smiles_col"]].strip())
            y.append(float(row[spec["target_col"]]))

    kept_smiles, kept_y, features, fps, scaffolds = [], [], [], [], []
    for smi, value in zip(smiles, y):
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        kept_smiles.append(smi)
        kept_y.append(value)
        features.append(ecfp6_counts(mol))
        fps.append(ecfp4_bits(mol))
        scaffolds.append(murcko_scaffold(mol))

    return Dataset(
        name=name,
        label=spec["label"],
        smiles=kept_smiles,
        y=np.array(kept_y, dtype=float),
        features=np.vstack(features),
        fps=fps,
        scaffolds=scaffolds,
    )
