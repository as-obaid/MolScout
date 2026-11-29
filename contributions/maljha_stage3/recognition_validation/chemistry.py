"""RDKit-based validation and reference scoring (not model inference)."""
from __future__ import annotations
from typing import Any


def inspect_smiles(text: str | None) -> dict[str, Any]:
    """Parse SMILES; preserve raw text and return consistent structured errors.

    Valid RDKit syntax is NOT evidence of equivalence to a paper drawing.
    """
    from rdkit import Chem

    raw = text.strip() if isinstance(text, str) else ""
    result = {
        "raw_smiles": raw, "valid_smiles": False, "canonical_smiles": None,
        "canonical_no_stereo": None, "warnings": [],
    }
    if not raw:
        result["warnings"].append("empty_smiles")
        return result
    try:
        mol = Chem.MolFromSmiles(raw)
    except Exception:
        mol = None
    if mol is None:
        result["warnings"].append("rdkit_parse_error")
        return result
    result["valid_smiles"] = True
    result["canonical_smiles"] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    result["canonical_no_stereo"] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        result["warnings"].append("wildcard_atom")
    if len(Chem.GetMolFrags(mol)) > 1:
        result["warnings"].append("disconnected_fragments")
    if len(raw) > 400:
        result["warnings"].append("unusually_long_smiles")
    common_elements = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
    if any(atom.GetAtomicNum() not in common_elements | {0} for atom in mol.GetAtoms()):
        result["warnings"].append("uncommon_element")
    return result


def compare_to_reference(prediction: str | None, reference: str | None) -> dict[str, Any] | None:
    """Compute exact graph/stereo and fingerprint similarity only with ground truth.

    Similarity is reported as null for invalid pairs, not imputed as perfect.
    """
    if not isinstance(reference, str) or not reference.strip():
        return None
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    p = inspect_smiles(prediction)
    r = inspect_smiles(reference)
    result: dict[str, Any] = {
        "reference_smiles": reference.strip(),
        "reference_valid": r["valid_smiles"],
        "strict_exact": False,
        "no_stereo_exact": False,
        "tanimoto_morgan": None,
    }
    if not r["valid_smiles"] or not p["valid_smiles"]:
        return result
    result["strict_exact"] = p["canonical_smiles"] == r["canonical_smiles"]
    result["no_stereo_exact"] = p["canonical_no_stereo"] == r["canonical_no_stereo"]
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    a = Chem.MolFromSmiles(p["canonical_smiles"])
    b = Chem.MolFromSmiles(r["canonical_smiles"])
    result["tanimoto_morgan"] = round(float(DataStructs.TanimotoSimilarity(fp.GetFingerprint(a), fp.GetFingerprint(b))), 6)
    return result
