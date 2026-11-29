"""The records this module reads and writes, and their files.

Three inputs, each read once and never changed:

- reads: `recognition_results.jsonl` from the recognition module (contributions/maljha_stage3,
  schema 1.0). One record per region, with each reader's answer under `predictions`.
- tables: MolScout's `molecules_rules.jsonl`. A row with `source` "table" is a row of an R-group
  or compound table. A row with `source` "drawn" is used only for the compound label it ties to a
  drawing. Rows with other sources ("name", "32b") are not read.
- ground truth: a CSV with the columns `paper_id` and `smiles`, and an optional `label`.

Only the fields named in this file are read. A reads record may carry `reference_smiles` or
`reference_metrics`, the ground truth the recognition module uses for its own checks. Neither is
read, so neither can reach an output file.

Pages are 1-based. Boxes are `[x0, y0, x1, y1]` in PDF points with the origin at the top left, as
in MolScout. The output columns start with MolScout's eight molecules.csv columns, in its order.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

STATUSES = ("accepted", "review", "abstained")  # molscout.pipeline.schema.STATUSES
ACCEPTED, REVIEW, ABSTAINED = STATUSES
DRAWN, TABLE = "drawn", "table"  # the two MolScout sources this module writes

MOLSCOUT_COLUMNS = ("paper_id", "label", "smiles", "page", "bbox", "source", "status", "confidence")
EXTRA_COLUMNS = (
    "molecule_id", "inchikey", "agreeing_readers", "region_id", "table_id", "row",
    "reasons", "candidates", "provenance",
)
MOLECULE_COLUMNS = MOLSCOUT_COLUMNS + EXTRA_COLUMNS


@dataclass(frozen=True)
class Read:
    """One reader's answer for one region. `version` is optional and not in schema 1.0."""

    reader: str
    smiles: str | None
    error: str | None = None
    version: str | None = None


@dataclass(frozen=True)
class Region:
    """One drawing and its reads: one line of the reads file."""

    paper_id: str
    region_id: str
    page: int | None
    bbox: list[float] | None
    reads: tuple[Read, ...]
    line: int


@dataclass(frozen=True)
class TableRow:
    """One table row as MolScout's table stage built it. `region_id` is optional and not yet written by MolScout."""

    paper_id: str
    label: str | None
    smiles: str | None
    page: int | None
    bbox: list[float] | None
    table_id: str | None
    row: int | None
    region_id: str | None
    confidence: float | None
    upstream_status: str | None
    upstream_reasons: tuple[str, ...]
    line: int


@dataclass(frozen=True)
class LabelLink:
    """A compound label MolScout's linking step tied to a drawing. MolScout 0.1.0 writes no `region_id`."""

    paper_id: str
    label: str
    page: int | None
    bbox: list[float] | None
    region_id: str | None


@dataclass(frozen=True)
class TruthRow:
    """One ground-truth molecule: a line of the ground-truth CSV."""

    paper_id: str
    smiles: str
    label: str | None
    line: int


@dataclass(frozen=True)
class InputFile:
    """An input file as provenance names it: its file name (never its full path) and its SHA-256."""

    name: str
    sha256: str


@dataclass(frozen=True)
class Molecule:
    """One output molecule (a line of molecules.jsonl). The first eight fields are MolScout's columns."""

    paper_id: str
    label: str | None
    smiles: str | None
    page: int | None
    bbox: list[float] | None
    source: str
    status: str
    confidence: float | None
    molecule_id: str
    inchikey: str | None
    agreeing_readers: list[str]
    region_id: str | None
    table_id: str | None
    row: int | None
    reasons: list[str]
    candidates: list[dict[str, Any]]
    provenance: dict[str, Any]


# ---- Reading ------------------------------------------------------------------------------------


def input_file(path: Path) -> InputFile:
    """The provenance entry of an input file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return InputFile(name=path.name, sha256=digest.hexdigest())


def read_json_lines(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """(line number, object) for every non-blank line; ValueError names the file and line of a bad one."""
    records = []
    with path.open(encoding="utf-8") as handle:
        for number, text in enumerate(handle, start=1):
            if not text.strip():
                continue
            try:
                data = json.loads(text)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path.name}:{number}: not JSON ({err.msg})") from err
            if not isinstance(data, dict):
                raise ValueError(f"{path.name}:{number}: expected a JSON object")
            records.append((number, data))
    return records


def load_regions(path: Path) -> list[Region]:
    """Every region of the reads file. Two records with the same paper and region raise ValueError."""
    regions = [region_from_record(record, line) for line, record in read_json_lines(path)]
    seen: set[tuple[str, str]] = set()
    for region in regions:
        key = (region.paper_id, region.region_id)
        if key in seen:
            raise ValueError(f"{path.name}:{region.line}: region {region.region_id} of {region.paper_id} appears twice")
        seen.add(key)
    return regions


def region_from_record(record: dict[str, Any], line: int) -> Region:
    """A Region from one recognition_results.jsonl record. Reads are kept in reader-name order."""
    paper_id, region_id = _text(record.get("paper_id")), _text(record.get("region_id"))
    if paper_id is None or region_id is None:
        raise ValueError(f"line {line}: a reads record needs paper_id and region_id")
    predictions = record.get("predictions") or {}
    if not isinstance(predictions, dict) or not all(isinstance(p, dict) for p in predictions.values()):
        raise ValueError(f"line {line}: predictions must map each reader to an object")
    reads = tuple(_read(str(name), predictions[name]) for name in sorted(predictions))
    return Region(paper_id, region_id, _page(record.get("page_id")), _bbox(record.get("bbox")), reads, line)


def _read(reader: str, prediction: dict[str, Any]) -> Read:
    """One reader's answer. The reader's own SMILES (`raw_smiles`) is used; validity is checked again later."""
    smiles = _text(prediction.get("raw_smiles")) or _text(prediction.get("canonical_smiles"))
    return Read(reader, smiles, _text(prediction.get("inference_error")), _text(prediction.get("version")))


def load_tables(path: Path) -> tuple[list[TableRow], list[LabelLink]]:
    """The table rows and the drawing labels of a molecules_rules.jsonl file."""
    rows, links = [], []
    for line, record in read_json_lines(path):
        if record.get("source") == TABLE:
            rows.append(table_from_record(record, line))
        elif record.get("source") == DRAWN and _text(record.get("label")) and _text(record.get("paper_id")):
            links.append(
                LabelLink(
                    paper_id=_text(record["paper_id"]),
                    label=_text(record["label"]),
                    page=_page(record.get("page")),
                    bbox=_bbox(record.get("bbox")),
                    region_id=_text(record.get("region_id")),
                )
            )
    return rows, links


def table_from_record(record: dict[str, Any], line: int) -> TableRow:
    """A TableRow from one MolScout Molecule record with source "table"."""
    paper_id = _text(record.get("paper_id"))
    if paper_id is None:
        raise ValueError(f"line {line}: a table row needs paper_id")
    row = record.get("row")
    confidence = record.get("confidence")
    return TableRow(
        paper_id=paper_id,
        label=_text(record.get("label")),
        smiles=_text(record.get("smiles")),
        page=_page(record.get("page")),
        bbox=_bbox(record.get("bbox")),
        table_id=_text(record.get("table_id")),
        row=row if isinstance(row, int) and not isinstance(row, bool) else None,
        region_id=_text(record.get("region_id")),
        confidence=float(confidence) if _is_number(confidence) else None,
        upstream_status=_text(record.get("status")),
        upstream_reasons=tuple(str(r) for r in record.get("reasons") or ()),
        line=line,
    )


def load_truth(path: Path) -> list[TruthRow]:
    """The ground-truth CSV. A missing column or an empty paper_id or smiles raises ValueError."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"paper_id", "smiles"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing column(s) {sorted(missing)}")
        rows = []
        for number, record in enumerate(reader, start=2):  # line 1 is the header
            paper_id, smiles = _text(record.get("paper_id")), _text(record.get("smiles"))
            if paper_id is None or smiles is None:
                raise ValueError(f"{path.name}:{number}: paper_id and smiles must not be empty")
            rows.append(TruthRow(paper_id, smiles, _text(record.get("label")), number))
    return rows


# ---- Writing ------------------------------------------------------------------------------------


def write_jsonl(path: Path, records: Iterable[Any]) -> None:
    """One JSON object per line, written to a temporary file and renamed into place (as MolScout's schema.py)."""
    lines = [json.dumps(_as_dict(r), ensure_ascii=False, allow_nan=False) + "\n" for r in records]
    _replace(path, "".join(lines))


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """A CSV with a header row, written the same way."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    try:
        with partial.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def molecule_row(molecule: Molecule) -> list[str]:
    """A molecules.csv row. bbox is `x0,y0,x1,y1` as in MolScout; lists are joined with ";"; nested data is JSON."""
    return [
        molecule.paper_id,
        molecule.label or "",
        molecule.smiles or "",
        "" if molecule.page is None else str(molecule.page),
        "" if molecule.bbox is None else ",".join(repr(float(v)) for v in molecule.bbox),
        molecule.source,
        molecule.status,
        "" if molecule.confidence is None else repr(float(molecule.confidence)),
        molecule.molecule_id,
        molecule.inchikey or "",
        ";".join(molecule.agreeing_readers),
        molecule.region_id or "",
        molecule.table_id or "",
        "" if molecule.row is None else str(molecule.row),
        ";".join(molecule.reasons),
        json.dumps(molecule.candidates, ensure_ascii=False),
        json.dumps(molecule.provenance, ensure_ascii=False),
    ]


# ---- Field checks -------------------------------------------------------------------------------


def _text(value: object) -> str | None:
    """A non-empty stripped string, or None."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _page(value: object) -> int | None:
    """A 1-based page number from an int or a numeric string; anything else is None."""
    text = _text(value)
    if text is None or not text.isdigit() or int(text) < 1:
        return None
    return int(text)


def _bbox(value: object) -> list[float] | None:
    """Four finite numbers with x0 <= x1 and y0 <= y1, or None (as molscout.pipeline.export)."""
    if not isinstance(value, list | tuple) or len(value) != 4 or not all(_is_number(v) for v in value):
        return None
    box = [float(v) for v in value]
    return box if box[0] <= box[2] and box[1] <= box[3] else None


def _as_dict(record: Any) -> dict[str, Any]:
    return asdict(record) if hasattr(record, "__dataclass_fields__") else dict(record)


def _replace(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    try:
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
