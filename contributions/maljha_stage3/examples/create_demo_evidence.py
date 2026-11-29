"""Create verifiable SAMPLE input/output with scripted readers, not real ML predictions.

Run from the module root: python examples/create_demo_evidence.py
"""
import json
import sys
from pathlib import Path
# Allow the checked-out repository module to run before editable installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdkit import Chem
from rdkit.Chem import Draw
from recognition_validation.pipeline import run_from_jsonl

class FixedReader:
    def __init__(self, name, smiles):
        self.name, self.smiles = name, smiles

    def predict(self, image_path):
        return self.smiles


def main():
    root = Path(__file__).resolve().parent
    crop = root / "synthetic_ethanol.png"
    Draw.MolToFile(Chem.MolFromSmiles("CCO"), str(crop), size=(400, 250))
    record = {
        "paper_id": "synthetic_demo", "page_id": 1, "region_id": "region_001",
        "crop_path": crop.name, "bbox": [10, 10, 390, 240],
        "detection_confidence": 0.99, "reference_smiles": "CCO"
    }
    manifest = root / "demo_detections.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    summary = run_from_jsonl(manifest, root / "demo_output", [
        FixedReader("fixture_molscribe", "OCC"),
        FixedReader("fixture_decimer", "CCO")
    ])
    print(json.dumps(summary, indent=2))
    print("Wrote synthetic demo crop, input JSONL, output JSONL/CSV, and summary")
    print("IMPORTANT: fixed predictions demonstrate module I/O only, not ML inference.")

if __name__ == "__main__":
    main()
