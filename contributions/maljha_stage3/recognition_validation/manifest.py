"""Convert an upstream detection CSV into the shared JSONL integration contract.

Column names are explicit command-line arguments so we do not assume another
teammate's private/different schema. No images are read or changed here.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def convert_csv_manifest(input_csv: Path, output_jsonl: Path, *,
                         paper_col: str = "paper_id", page_col: str = "page_id",
                         region_col: str = "region_id", path_col: str = "crop_path",
                         confidence_col: str | None = None,
                         bbox_col: str | None = None) -> int:
    """Convert CSV detection index to the versioned JSONL crop manifest.

    Preserve arbitrary paper/page/region identifiers. Explicitly reject missing
    columns or IDs instead of producing silent mismatches downstream.
    """
    with input_csv.open(newline="", encoding="utf-8-sig") as inp:
        reader = csv.DictReader(inp)
        required_columns = (paper_col, page_col, region_col, path_col)
        absent = [c for c in required_columns if c not in (reader.fieldnames or [])]
        if absent:
            raise ValueError(f"Input CSV missing columns: {absent}")
        for optional in (confidence_col, bbox_col):
            if optional and optional not in (reader.fieldnames or []):
                raise ValueError(f"Input CSV missing selected optional column: {optional}")
        records = []
        for number, row in enumerate(reader, start=2):
            record = dict(zip(("paper_id", "page_id", "region_id", "crop_path"),
                              (row[paper_col], row[page_col], row[region_col], row[path_col])))
            if not all(str(x).strip() for x in record.values()):
                raise ValueError(f"Missing required field on CSV row {number}")
            if confidence_col and row[confidence_col]:
                value = float(row[confidence_col]);
                if not 0 <= value <= 1:
                    raise ValueError(f"Confidence outside [0, 1] on CSV row {number}")
                record["detection_confidence"] = value
            if bbox_col and row[bbox_col]:
                box = json.loads(row[bbox_col])
                if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box):
                    raise ValueError(f"Bounding box must be JSON array [x0,y0,x1,y1] on CSV row {number}")
                record["bbox"] = box
            records.append(record)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")
    return len(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Adapt upstream molecule-detection CSV to recognition JSONL")
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--paper-col", default="paper_id")
    parser.add_argument("--page-col", default="page_id")
    parser.add_argument("--region-col", default="region_id")
    parser.add_argument("--path-col", default="crop_path")
    parser.add_argument("--confidence-col", default=None)
    parser.add_argument("--bbox-col", default=None)
    args = parser.parse_args(argv)
    count = convert_csv_manifest(args.csv, args.out, paper_col=args.paper_col,
                                 page_col=args.page_col, region_col=args.region_col,
                                 path_col=args.path_col, confidence_col=args.confidence_col,
                                 bbox_col=args.bbox_col)
    print(f"Converted {count} detection records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
