"""Fingerprints, scaffolds and similarity. Thin wrappers over RDKit."""

from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

_ECFP4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_ECFP6_COUNTS = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)


def mol_from_smiles(smiles: str):
    """Parse a SMILES string. Returns None if RDKit cannot parse it."""
    return Chem.MolFromSmiles(smiles.strip())


def ecfp4_bits(mol):
    """Binary ECFP4 fingerprint, used for similarity only."""
    return _ECFP4.GetFingerprint(mol)


def ecfp6_counts(mol) -> np.ndarray:
    """Count-based Morgan fingerprint (radius 3), used as model features."""
    fp = _ECFP6_COUNTS.GetCountFingerprintAsNumPy(mol)
    return fp.astype(np.float64)


def murcko_scaffold(mol) -> str:
    """Bemis-Murcko scaffold as canonical SMILES. Empty string for acyclic molecules."""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold)


def max_similarity_to_set(query_fp, reference_fps) -> float:
    """Highest Tanimoto similarity between one molecule and a set of molecules."""
    if not reference_fps:
        return 0.0
    return float(max(DataStructs.BulkTanimotoSimilarity(query_fp, list(reference_fps))))


def similarity_matrix_rows(query_fps, reference_fps):
    """Yield one row of Tanimoto similarities per query molecule."""
    reference_fps = list(reference_fps)
    for fp in query_fps:
        yield np.array(DataStructs.BulkTanimotoSimilarity(fp, reference_fps))
