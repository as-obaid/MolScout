import csv
import json
from pathlib import Path
import pytest
from recognition_validation.manifest import convert_csv_manifest


def test_convert_custom_csv_columns(tmp_path: Path):
    src = tmp_path / "crops.csv"
    with src.open("w", newline="", encoding="utf8") as output:
        writer = csv.DictWriter(output, fieldnames=["paper", "page", "rid", "path", "conf", "box"])
        writer.writeheader()
        writer.writerow({"paper": "19", "page": "7", "rid": "r42", "path": "crop.png", "conf": "0.93", "box": "[1,2,30,40]"})
    dst = tmp_path / "detections.jsonl"
    count = convert_csv_manifest(src, dst, paper_col="paper", page_col="page", region_col="rid",
                                  path_col="path", confidence_col="conf", bbox_col="box")
    assert count == 1
    row = json.loads(dst.read_text())
    assert row["paper_id"] == "19" and row["page_id"] == "7" and row["region_id"] == "r42"
    assert row["bbox"] == [1, 2, 30, 40] and row["detection_confidence"] == 0.93


def test_required_column_error(tmp_path: Path):
    src = tmp_path / "wrong.csv"
    src.write_text("paper,page\n19,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        convert_csv_manifest(src, tmp_path / "out.jsonl")
