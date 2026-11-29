"""Write the example inputs: reads.jsonl, tables.jsonl and ground_truth.csv.

Every read and table row below is chosen by hand, so that each rule in rules.py fires and each result
can be checked by eye (see the README, Testing evidence). The molecules are well-known public drugs
and simple reagents.

This script fills in the fields the other modules would compute from those choices:

- reads.jsonl has the recognition module's output format (contributions/maljha_stage3, schema 1.0).
  `inspect_smiles`, `compare_to_reference` and `recognition_record` repeat the logic of that module's
  chemistry.py and pipeline.py, so canonical_smiles, warnings, comparison and review_reasons look as
  it writes them.
- tables.jsonl has MolScout's Molecule format (src/molscout/pipeline/schema.py). One drawn row also
  has a region_id, which MolScout does not write yet, to show both ways a label is found.

Region p1-r1 of paper_a carries a reference SMILES, as the recognition module writes it when its
input has ground truth. It is spelled in a way used nowhere else, so the tests can check that it never
reaches an output.

    python examples/make_example.py              # rewrites the three files next to this script
    python examples/make_example.py --out DIR    # writes them to DIR instead
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

TIMEOUT = "TimeoutExpired: reader timed out after 120 seconds"
REFERENCE = "OC(=O)c1ccccc1OC(C)=O"  # aspirin, in a spelling no reader below uses
COMMON_ELEMENTS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}  # as the recognition module's chemistry.py

# One entry per drawing: paper, page, region_id, bbox (PDF points), detection confidence,
# {reader: (SMILES, inference error, seconds)}, and whether the reads carry the reference.
REGIONS: list[tuple[str, int, str, list[float], float, dict[str, tuple[str, str | None, float]], bool]] = [
    # Aspirin from all three readers, written three ways: accepted, 3 of 3.
    ("paper_a", 1, "p1-r1", [72.0, 96.0, 216.0, 180.0], 0.98, {
        "molglyph": ("CC(=O)Oc1ccccc1C(=O)O", None, 0.24),
        "molnextr": ("O=C(O)c1ccccc1OC(C)=O", None, 0.31),
        "molscribe": ("CC(=O)OC1=CC=CC=C1C(=O)O", None, 0.09)}, True),
    # Caffeine twice, theophylline once: accepted, 2 of 3.
    ("paper_a", 1, "p1-r2", [300.0, 96.0, 452.0, 188.0], 0.97, {
        "molglyph": ("Cn1c(=O)c2c(ncn2C)n(C)c1=O", None, 0.26),
        "molnextr": ("Cn1c(=O)c2[nH]cnc2n(C)c1=O", None, 0.33),
        "molscribe": ("CN1C=NC2=C1C(=O)N(C)C(=O)N2C", None, 0.10)}, False),
    # Paracetamol, acetanilide and 4-aminophenol: abstained, no_agreement.
    ("paper_a", 1, "p1-r3", [72.0, 402.0, 204.0, 470.0], 0.95, {
        "molglyph": ("CC(=O)Nc1ccc(O)cc1", None, 0.22),
        "molnextr": ("CC(=O)Nc1ccccc1", None, 0.29),
        "molscribe": ("Nc1ccc(O)cc1", None, 0.08)}, False),
    # (S)-ibuprofen, a timeout and (R)-ibuprofen: review, stereo_disagree.
    ("paper_a", 2, "p2-r1", [80.0, 120.0, 262.0, 212.0], 0.96, {
        "molglyph": ("CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O", None, 0.27),
        "molnextr": ("", TIMEOUT, 120.0),
        "molscribe": ("CC(C)CC1=CC=C(C=C1)[C@@H](C)C(=O)O", None, 0.11)}, False),
    # (R)-naproxen twice, (S)-naproxen once: accepted with the wrong stereo.
    ("paper_a", 2, "p2-r2", [320.0, 118.0, 500.0, 214.0], 0.96, {
        "molglyph": ("COc1ccc2cc(ccc2c1)[C@@H](C)C(=O)O", None, 0.28),
        "molnextr": ("COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O", None, 0.34),
        "molscribe": ("COC1=CC2=CC=C(C=C2C=C1)[C@@H](C)C(=O)O", None, 0.12)}, False),
    # Empty, unreadable, and dummy atoms only: abstained, no_valid_read.
    ("paper_a", 2, "p2-r3", [320.0, 500.0, 420.0, 560.0], 0.61, {
        "molglyph": ("", None, 0.19),
        "molnextr": ("C1CC(", None, 0.27),
        "molscribe": ("*C(*)=O", None, 0.07)}, False),
    # Benzoic acid, a reagent not in the ground truth: accepted, a false positive.
    ("paper_a", 2, "p2-r4", [80.0, 600.0, 182.0, 652.0], 0.93, {
        "molglyph": ("OC(=O)c1ccccc1", None, 0.21),
        "molnextr": ("O=C(O)c1ccccc1", None, 0.28),
        "molscribe": ("OC(=O)C1=CC=CC=C1", None, 0.08)}, False),
    # Compound 2a, paracetamol from all three; table row 0 gives it too: one merged record.
    ("paper_b", 1, "p1-r1", [72.0, 90.0, 230.0, 170.0], 0.97, {
        "molglyph": ("CC(=O)Nc1ccc(O)cc1", None, 0.23),
        "molnextr": ("Oc1ccc(NC(C)=O)cc1", None, 0.30),
        "molscribe": ("CC(=O)NC1=CC=C(O)C=C1", None, 0.09)}, False),
    # Compound 2b, 4-ethoxyaniline twice; table row 1 gives phenacetin: drawn_table_conflict.
    ("paper_b", 1, "p1-r2", [300.0, 90.0, 470.0, 170.0], 0.97, {
        "molglyph": ("CCOc1ccc(N)cc1", None, 0.24),
        "molnextr": ("CCOc1ccc(NC(C)=O)cc1", None, 0.31),
        "molscribe": ("CCOC1=CC=C(N)C=C1", None, 0.10)}, False),
]

# Rows of paper_b's molecules_rules.jsonl: label, SMILES, bbox, source, table_id, row, status, reasons,
# confidence, region_id. The two drawn rows give labels 2a (found by box) and 2b (found by region_id).
TABLE_ROWS: list[tuple[str, str, list[float], str, str | None, int | None, str, list[str], float, str | None]] = [
    ("2a", "CC(=O)Nc1ccc(O)cc1", [74.0, 92.0, 228.0, 168.0], "drawn", None, None, "accepted", [], 1.0, None),
    ("2b", "CCOc1ccc(N)cc1", [300.0, 90.0, 470.0, 170.0], "drawn", None, None, "accepted", [], 0.6667, "p1-r2"),
    ("2a", "CC(=O)Nc1ccc(O)cc1", [72.0, 540.0, 540.0, 556.0], "table", "p1-t1", 0, "accepted", [], 1.0, None),
    ("2b", "CCOc1ccc(NC(C)=O)cc1", [72.0, 556.0, 540.0, 572.0], "table", "p1-t1", 1, "accepted", [], 1.0, None),
    ("2c", "CC(=O)Nc1ccc([*:1])cc1", [72.0, 572.0, 540.0, 588.0], "table", "p1-t1", 2, "abstained",
     ["R1 cell could not be read"], 0.0, None),
]

GROUND_TRUTH = """paper_id,smiles,label
paper_a,CC(=O)Oc1ccccc1C(=O)O,aspirin
paper_a,Cn1c(=O)c2c(ncn2C)n(C)c1=O,caffeine
paper_a,CC(=O)Nc1ccc(O)cc1,paracetamol
paper_a,CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O,(S)-ibuprofen
paper_a,COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O,(S)-naproxen
paper_a,CN(C)C(=N)N=C(N)N,metformin
paper_b,CC(=O)Nc1ccc(O)cc1,2a
paper_b,CCOc1ccc(NC(C)=O)cc1,2b
paper_b,CC(=O)Nc1ccc(Cl)cc1,2c
"""


def inspect_smiles(text: str | None) -> dict[str, Any]:
    """RDKit validity, canonical SMILES with and without stereo, and warnings, as the recognition module writes them."""
    raw = text.strip() if isinstance(text, str) else ""
    result: dict[str, Any] = {
        "raw_smiles": raw, "valid_smiles": False, "canonical_smiles": None,
        "canonical_no_stereo": None, "warnings": [],
    }
    if not raw:
        result["warnings"].append("empty_smiles")
        return result
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(raw)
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
    if any(atom.GetAtomicNum() not in COMMON_ELEMENTS | {0} for atom in mol.GetAtoms()):
        result["warnings"].append("uncommon_element")
    return result


def compare_to_reference(prediction: str, reference: str) -> dict[str, Any]:
    """Exact match with and without stereo and Morgan Tanimoto against the reference, as the recognition module."""
    p, r = inspect_smiles(prediction), inspect_smiles(reference)
    result: dict[str, Any] = {
        "reference_smiles": reference.strip(), "reference_valid": r["valid_smiles"],
        "strict_exact": False, "no_stereo_exact": False, "tanimoto_morgan": None,
    }
    if not (p["valid_smiles"] and r["valid_smiles"]):
        return result
    result["strict_exact"] = p["canonical_smiles"] == r["canonical_smiles"]
    result["no_stereo_exact"] = p["canonical_no_stereo"] == r["canonical_no_stereo"]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    a, b = (generator.GetFingerprint(Chem.MolFromSmiles(x["canonical_smiles"])) for x in (p, r))
    result["tanimoto_morgan"] = round(float(DataStructs.TanimotoSimilarity(a, b)), 6)
    return result


def recognition_record(paper_id: str, page: int, region_id: str, bbox: list[float], confidence: float,
                       reads: dict[str, tuple[str, str | None, float]], with_reference: bool) -> dict[str, Any]:
    """One recognition_results.jsonl record, with the recognition module's review reasons and comparison."""
    predictions, reasons = {}, []
    for reader, (smiles, error, seconds) in reads.items():
        prediction = inspect_smiles(None if error else smiles)  # a failed reader gives no SMILES
        prediction["inference_error"] = error
        prediction["elapsed_seconds"] = seconds
        prediction["reference_metrics"] = (
            compare_to_reference(prediction["raw_smiles"], REFERENCE) if with_reference else None
        )
        predictions[reader] = prediction
        if error:
            reasons.append(f"{reader}_inference_error")
        if not prediction["valid_smiles"]:
            reasons.append(f"{reader}_invalid_smiles")
        reasons.extend(f"{reader}_{warning}" for warning in prediction["warnings"])

    valid = [p for p in predictions.values() if p["valid_smiles"]]
    all_valid = len(valid) == len(predictions)
    comparison = {
        "all_models_valid": all_valid,
        "same_canonical_smiles": len({p["canonical_smiles"] for p in valid}) == 1 if all_valid else None,
        "same_connectivity_no_stereo": len({p["canonical_no_stereo"] for p in valid}) == 1 if all_valid else None,
    }
    if all_valid and not comparison["same_canonical_smiles"]:
        reasons.append("model_disagreement")
    return {
        "schema_version": "1.0", "paper_id": paper_id, "page_id": page, "region_id": region_id,
        "crop_path": f"crops/{paper_id}/{region_id}.png", "bbox": bbox, "detection_confidence": confidence,
        "predictions": predictions, "comparison": comparison,
        "review_required": bool(reasons), "review_reasons": sorted(set(reasons)),
    }


def molecule_record(label: str, smiles: str, bbox: list[float], source: str, table_id: str | None,
                    row: int | None, status: str, reasons: list[str], confidence: float,
                    region_id: str | None) -> dict[str, Any]:
    """One molecules_rules.jsonl row of paper_b, in the field order of MolScout's Molecule."""
    record = {
        "paper_id": "paper_b", "label": label, "smiles": smiles, "page": 1, "bbox": bbox, "source": source,
        "table_id": table_id, "row": row, "status": status, "reasons": reasons, "confidence": confidence,
    }
    if region_id:
        record["region_id"] = region_id
    return record


def write_lines(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the example's reads, table rows and ground truth.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent, help="folder to write to")
    out = parser.parse_args(argv).out
    out.mkdir(parents=True, exist_ok=True)
    write_lines(out / "reads.jsonl", [recognition_record(*region) for region in REGIONS])
    write_lines(out / "tables.jsonl", [molecule_record(*row) for row in TABLE_ROWS])
    (out / "ground_truth.csv").write_text(GROUND_TRUTH, encoding="utf-8")
    print(f"Wrote reads.jsonl, tables.jsonl and ground_truth.csv to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
