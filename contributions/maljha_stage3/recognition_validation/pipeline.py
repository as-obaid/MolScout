"""Integration contract: detected crop records -> validated recognition records."""
from __future__ import annotations
from collections import Counter
import csv
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable
from .adapters import Recognizer
from .chemistry import compare_to_reference, inspect_smiles

SCHEMA_VERSION = "1.0"
REQUIRED = ("paper_id", "page_id", "region_id", "crop_path")


def resolve_crop(record: dict[str, Any], input_dir: Path, crop_root: Path | None) -> Path:
    raw = Path(str(record["crop_path"]))
    if raw.is_absolute():
        return raw
    return (crop_root or input_dir).joinpath(raw).resolve()


def process_records(
    records: Iterable[dict[str, Any]], readers: list[Recognizer],
    input_dir: Path, crop_root: Path | None = None,
    min_detection_confidence: float = 0.5
) -> list[dict[str, Any]]:
    """Recognize each detected crop; preserve source IDs and per-model errors.

    A failed model/region is recorded without aborting the batch.
    """
    if not readers or len({m.name for m in readers}) != len(readers):
        raise ValueError("Provide at least one recognizer with a unique name")
    outputs = []
    keys: set[tuple[str, str, str]] = set()
    for index, source in enumerate(records, start=1):
        missing = [field for field in REQUIRED if not source.get(field) and source.get(field) != 0]
        if missing:
            raise ValueError(f"Input record {index}: missing {missing}")
        identity = tuple(str(source[k]) for k in REQUIRED[:3])
        if identity in keys:
            raise ValueError(f"Duplicate (paper_id, page_id, region_id): {identity}")
        keys.add(identity)
        image_path = resolve_crop(source, input_dir, crop_root)
        score = source.get("detection_confidence")
        reasons = []
        if isinstance(score, (float, int)) and score < min_detection_confidence:
            reasons.append("low_detection_confidence")
        result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "paper_id": source["paper_id"], "page_id": source["page_id"],
            "region_id": source["region_id"], "crop_path": str(source["crop_path"]),
            "bbox": source.get("bbox"), "detection_confidence": score,
            "predictions": {}, "comparison": {},
            "review_required": False, "review_reasons": [],
        }
        for model in readers:
            started = time.perf_counter()
            try:
                if not image_path.is_file():
                    raise FileNotFoundError(f"Crop not found: {image_path}")
                raw = model.predict(image_path)
                pred = inspect_smiles(raw)
                pred["inference_error"] = None
            except Exception as exc:
                pred = inspect_smiles(None)
                pred["inference_error"] = f"{type(exc).__name__}: {exc}"[:500]
            pred["elapsed_seconds"] = round(time.perf_counter() - started, 4)
            pred["reference_metrics"] = compare_to_reference(
                pred["raw_smiles"], source.get("reference_smiles")
            )
            result["predictions"][model.name] = pred
            if pred["inference_error"]:
                reasons.append(f"{model.name}_inference_error")
            if not pred["valid_smiles"]:
                reasons.append(f"{model.name}_invalid_smiles")
            reasons.extend(f"{model.name}_{w}" for w in pred["warnings"])
        valid = [p for p in result["predictions"].values() if p["valid_smiles"]]
        all_valid = len(valid) == len(readers)
        result["comparison"] = {
            "all_models_valid": all_valid,
            "same_canonical_smiles": (len({p["canonical_smiles"] for p in valid}) == 1) if all_valid and len(readers)>1 else None,
            "same_connectivity_no_stereo": (len({p["canonical_no_stereo"] for p in valid}) == 1) if all_valid and len(readers)>1 else None,
        }
        if len(readers)>1 and all_valid and not result["comparison"]["same_canonical_smiles"]:
            reasons.append("model_disagreement")
        result["review_reasons"] = sorted(set(reasons))
        result["review_required"] = bool(reasons)
        outputs.append(result)
    return outputs


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records = []
    for lineno, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at line {lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Input line {lineno} must be an object")
        records.append(obj)
    return records


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_csv(path: Path, records: list[dict[str, Any]], names: list[str]) -> None:
    """One row per detected crop; model-specific columns use their reader name."""
    columns = ["paper_id", "page_id", "region_id", "crop_path", "review_required", "review_reasons"]
    for name in names:
        columns.extend(f"{name}_{v}" for v in ("smiles", "valid", "canonical", "exact", "no_stereo_exact", "error"))
    columns.extend(["same_canonical_smiles", "same_connectivity_no_stereo"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            row = {k: record[k] for k in columns[:5]}
            row["review_reasons"] = ";".join(record["review_reasons"])
            for name in names:
                p = record["predictions"][name]
                r = p["reference_metrics"] or {}
                for suffix, value in {
                    "smiles": p["raw_smiles"], "valid": p["valid_smiles"],
                    "canonical": p["canonical_smiles"], "exact": r.get("strict_exact"),
                    "no_stereo_exact": r.get("no_stereo_exact"), "error": p["inference_error"]
                }.items():
                    row[f"{name}_{suffix}"] = value
            row["same_canonical_smiles"] = record["comparison"]["same_canonical_smiles"]
            row["same_connectivity_no_stereo"] = record["comparison"]["same_connectivity_no_stereo"]
            writer.writerow(row)
    os.replace(tmp, path)


def run_from_jsonl(
    input_path: Path, output_dir: Path, readers: list[Recognizer],
    crop_root: Path | None = None
) -> dict[str, Any]:
    """Main integration entry point used by the PDF-extraction teammate."""
    raw_records = read_jsonl(input_path)
    results = process_records(raw_records, readers, input_path.parent, crop_root)
    names = [r.name for r in readers]
    write_jsonl_atomic(output_dir / "recognition_results.jsonl", results)
    write_csv(output_dir / "recognition_results.csv", results, names)
    summary = {
        "schema_version": SCHEMA_VERSION, "regions": len(results),
        "models": {n: {"valid_count": sum(int(x["predictions"][n]["valid_smiles"]) for x in results)} for n in names},
        "review_required_count": sum(int(x["review_required"]) for x in results),
        "reference_scoring_note": "Exact match and Tanimoto calculated only when input includes reference_smiles; validity is not accuracy.",
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
