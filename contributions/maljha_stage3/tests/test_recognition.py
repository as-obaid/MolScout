from pathlib import Path
import json
import pytest
from PIL import Image
from recognition_validation.chemistry import inspect_smiles, compare_to_reference
from recognition_validation.pipeline import process_records, run_from_jsonl
from recognition_validation.adapters import ExternalBridgeRecognizer

class FakeReader:
    def __init__(self, name, output):
        self.name, self.output = name, output
    def predict(self, image_path):
        return self.output

@pytest.fixture
def setup_sample(tmp_path):
    Image.new("RGB", (128, 96), "white").save(tmp_path / "crop.png")
    record = {"paper_id": "paper_19", "page_id": 5, "region_id": "mol_001", "crop_path": "crop.png", "bbox": [0, 1, 20, 21], "reference_smiles": "CCO"}
    return tmp_path, record

def test_rdkit_normalization():
    a = inspect_smiles("OCC")
    b = inspect_smiles("CCO")
    assert a["valid_smiles"]
    assert a["canonical_smiles"] == b["canonical_smiles"]

def test_invalid_and_fragment_flags():
    assert not inspect_smiles("not_smiles")["valid_smiles"]
    assert "disconnected_fragments" in inspect_smiles("CC.O")["warnings"]
    assert "wildcard_atom" in inspect_smiles("*CC")["warnings"]

def test_reference_metrics():
    match = compare_to_reference("OCC", "CCO")
    assert match["strict_exact"] and match["no_stereo_exact"]
    assert match["tanimoto_morgan"] == 1.0
    assert compare_to_reference("CCO", None) is None

def test_module_contract_and_export(setup_sample):
    root, record = setup_sample
    input_path = root / "detections.jsonl"
    input_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    summary = run_from_jsonl(input_path, root / "out", [FakeReader("reader_a", "OCC"), FakeReader("reader_b", "CCO")])
    assert summary["regions"] == 1
    result = json.loads((root / "out/recognition_results.jsonl").read_text().strip())
    assert result["paper_id"] == "paper_19"
    assert result["page_id"] == 5
    assert result["region_id"] == "mol_001"
    assert result["comparison"]["same_canonical_smiles"] is True
    assert result["predictions"]["reader_a"]["reference_metrics"]["strict_exact"] is True
    assert (root / "out/recognition_results.csv").exists()

def test_disagreement_requires_review(setup_sample):
    root, record = setup_sample
    result = process_records([record], [FakeReader("reader_a", "CCO"), FakeReader("reader_b", "CCN")], root)[0]
    assert result["review_required"]
    assert "model_disagreement" in result["review_reasons"]

def test_missing_crop_recorded_not_crash(setup_sample):
    root, record = setup_sample
    record["crop_path"] = "not_present.png"
    out = process_records([record], [FakeReader("reader", "CCO")], root)[0]
    assert "FileNotFoundError" in out["predictions"]["reader"]["inference_error"]
    assert out["review_required"]

def test_duplicate_ids_rejected(setup_sample):
    root, record = setup_sample
    with pytest.raises(ValueError, match="Duplicate"):
        process_records([record, record], [FakeReader("reader", "CCO")], root)

def test_external_bridge(setup_sample):
    root, record = setup_sample
    bridge = root / "bridge.py"
    bridge.write_text('import json,sys\nprint(json.dumps({"smiles":"CCO"}))\n', encoding="utf-8")
    result = process_records([record], [ExternalBridgeRecognizer("molglyph", bridge)], root)[0]
    assert result["predictions"]["molglyph"]["valid_smiles"] is True
