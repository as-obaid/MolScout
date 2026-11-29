"""Reconcile: from reads and table rows to one record per molecule, by the group's rules (Assignment 1.4).

A drawing is one region read by several readers. A read is valid when it has no error and
keys.keys_for gives it an InChIKey. The valid reads are grouped by InChIKey and, failing that, by
the key's connectivity block. The largest group must be unique: two groups of the same largest size
are a tie and agree on nothing.

| Case | status | reasons |
|:--|:--|:--|
| the largest InChIKey group has 2 or more reads | accepted | |
| else the largest connectivity group has 2 or more reads | review | stereo_disagree |
| else at least one valid read | abstained | no_agreement |
| no valid read | abstained | no_valid_read |
| a table row that has an InChIKey | accepted | |
| a table row without one (empty, unreadable, or an R-group slot still open) | abstained | rgroup_incomplete |
| a drawing and a table row with the same label and different InChIKeys | review (both) | drawn_table_conflict |

An accepted drawing takes the canonical SMILES of the first read of the winning group, in reader-name
order. A stereo_disagree record takes the shared skeleton with its stereo removed, since that is all
the readers agree on. Missing chemistry is not guessed: an abstained record has no SMILES, and every
read stays in `candidates`, for accepted records too, as the evidence for the vote.

confidence = agreeing reads / readers asked, failed reads included, as in MolScout's vote.py; 0.0
for an abstained record. A table row keeps the confidence MolScout gave it.

Labels: a drawing takes the label of the "drawn" row with its region_id. MolScout 0.1.0 writes no
region_id, so until it does, a drawing takes the label of the drawn row on the same page whose box
overlaps its own most, with intersection over union of at least MIN_LABEL_OVERLAP. Labels compare
without case and surrounding spaces.

Merge: records of one paper with the same InChIKey become one record. It keeps the best status
(accepted, then review, then abstained; the first record on a tie), the highest confidence, every
label joined with ";" (as MolScout writes aliases), the union of agreeing readers, the region_id and
the table row of the records it joins, every candidate and every provenance entry, and the reason
"merged_duplicate". Records without an InChIKey never merge. Statuses only move down, except through
the merge, as in MolScout's finalize.py.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from dataclasses import replace
from typing import Any, TypeVar

from reconcile_eval import __version__
from reconcile_eval.keys import Keys, keys_for, without_stereo
from reconcile_eval.records import (
    ABSTAINED,
    ACCEPTED,
    DRAWN,
    REVIEW,
    STATUSES,
    TABLE,
    InputFile,
    LabelLink,
    Molecule,
    Read,
    Region,
    TableRow,
)

STEREO_DISAGREE = "stereo_disagree"
NO_AGREEMENT = "no_agreement"
NO_VALID_READ = "no_valid_read"
RGROUP_INCOMPLETE = "rgroup_incomplete"
DRAWN_TABLE_CONFLICT = "drawn_table_conflict"
MERGED_DUPLICATE = "merged_duplicate"

MIN_AGREEING = 2  # independent readers that must give the same structure
MIN_LABEL_OVERLAP = 0.5  # intersection over union a drawn row's box needs to lend its label to a region
STATUS_RANK = {status: rank for rank, status in enumerate(STATUSES)}

T = TypeVar("T")


def reconcile(
    regions: Sequence[Region],
    table_rows: Sequence[TableRow] = (),
    label_links: Sequence[LabelLink] = (),
    *,
    reads_file: InputFile,
    tables_file: InputFile | None = None,
) -> list[Molecule]:
    """The final molecules: every region and table row reconciled, conflicts flagged, duplicates merged."""
    if table_rows and tables_file is None:
        raise ValueError("table rows need the tables file for their provenance")
    labels = link_labels(regions, label_links)
    drawn = [reconcile_region(r, labels.get((r.paper_id, r.region_id)), reads_file) for r in regions]
    tables = [reconcile_table_row(row, tables_file) for row in table_rows]
    molecules = merge_duplicates(flag_conflicts(drawn + tables))
    return sorted(assign_ids(molecules), key=lambda m: m.paper_id)  # stable: input order within a paper


# ---- Drawings -----------------------------------------------------------------------------------


def reconcile_region(region: Region, label: str | None, reads_file: InputFile) -> Molecule:
    """One drawing's record, by the reader rules in the module docstring."""
    keyed = [(read, keys) for read in region.reads if (keys := read_keys(read)) is not None]
    by_inchikey = largest_group(keyed, lambda pair: pair[1].inchikey)
    by_skeleton = None if by_inchikey else largest_group(keyed, lambda pair: pair[1].connectivity)

    if by_inchikey:
        status, reasons, agreeing, keys = ACCEPTED, [], by_inchikey, by_inchikey[0][1]
    elif by_skeleton:
        status, reasons, agreeing, keys = REVIEW, [STEREO_DISAGREE], by_skeleton, without_stereo(by_skeleton[0][1])
    else:
        status, reasons, agreeing, keys = ABSTAINED, [NO_AGREEMENT if keyed else NO_VALID_READ], [], None

    asked = len(region.reads)
    return Molecule(
        paper_id=region.paper_id,
        label=label,
        smiles=keys.smiles if keys else None,
        page=region.page,
        bbox=region.bbox,
        source=DRAWN,
        status=status,
        confidence=round(len(agreeing) / asked, 4) if asked else 0.0,
        molecule_id="",  # set by assign_ids once duplicates are merged
        inchikey=keys.inchikey if keys else None,
        agreeing_readers=[read.reader for read, _ in agreeing],
        region_id=region.region_id,
        table_id=None,
        row=None,
        reasons=reasons,
        candidates=[candidate(read.reader, read.smiles, read_keys(read), read.error) for read in region.reads],
        provenance=provenance(reads_file, region.line, {r.reader: r.version for r in region.reads if r.version}),
    )


def read_keys(read: Read) -> Keys | None:
    """The keys of a valid read; None for a failed read or one without an InChIKey."""
    return None if read.error else keys_for(read.smiles)


def largest_group(items: Sequence[T], key: Callable[[T], Hashable]) -> list[T] | None:
    """The items of the single largest group by `key`, when it has MIN_AGREEING or more; None on a tie."""
    if not items:
        return None
    sizes = Counter(key(item) for item in items)
    (top, size), *rest = sizes.most_common()
    if size < MIN_AGREEING or (rest and rest[0][1] == size):
        return None
    return [item for item in items if key(item) == top]


# ---- Table rows ---------------------------------------------------------------------------------


def reconcile_table_row(row: TableRow, tables_file: InputFile) -> Molecule:
    """One table row's record: accepted when its SMILES is a whole molecule, else rgroup_incomplete."""
    keys = keys_for(row.smiles)
    entry = provenance(tables_file, row.line, {})
    entry["inputs"][0].update(upstream_status=row.upstream_status, upstream_reasons=list(row.upstream_reasons))
    return Molecule(
        paper_id=row.paper_id,
        label=row.label,
        smiles=keys.smiles if keys else None,
        page=row.page,
        bbox=row.bbox,
        source=TABLE,
        status=ACCEPTED if keys else ABSTAINED,
        confidence=row.confidence if keys else 0.0,
        molecule_id="",
        inchikey=keys.inchikey if keys else None,
        agreeing_readers=[],
        region_id=row.region_id,
        table_id=row.table_id,
        row=row.row,
        reasons=[] if keys else [RGROUP_INCOMPLETE],
        candidates=[candidate(TABLE, row.smiles, keys, None)],
        provenance=entry,
    )


# ---- Labels -------------------------------------------------------------------------------------


def link_labels(regions: Sequence[Region], links: Sequence[LabelLink]) -> dict[tuple[str, str], str]:
    """(paper_id, region_id) -> label: by region_id when the drawn row has one, else by the best box overlap."""
    by_region = {(link.paper_id, link.region_id): link.label for link in links if link.region_id}
    unplaced = [link for link in links if not link.region_id]
    labels = {}
    for region in regions:
        key = (region.paper_id, region.region_id)
        label = by_region.get(key) or _label_by_box(region, unplaced)
        if label:
            labels[key] = label
    return labels


def _label_by_box(region: Region, links: Sequence[LabelLink]) -> str | None:
    # ponytail: scans every drawn row for every region; index by (paper, page) if papers grow to thousands of drawings
    if region.bbox is None:
        return None
    scored = [
        (overlap(region.bbox, link.bbox), link.label)
        for link in links
        if link.paper_id == region.paper_id and link.page == region.page and link.bbox is not None
    ]
    best = max(scored, default=(0.0, None), key=lambda pair: pair[0])
    return best[1] if best[0] >= MIN_LABEL_OVERLAP else None


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two `[x0, y0, x1, y1]` boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def label_key(label: str) -> str:
    return label.strip().casefold()


# ---- Across sources -----------------------------------------------------------------------------


def flag_conflicts(molecules: Sequence[Molecule]) -> list[Molecule]:
    """Send a drawing and a table row to review when they share a label but not an InChIKey."""
    by_label: dict[tuple[str, str], list[int]] = {}
    for index, molecule in enumerate(molecules):
        if molecule.label and molecule.inchikey and molecule.status != ABSTAINED:
            by_label.setdefault((molecule.paper_id, label_key(molecule.label)), []).append(index)

    conflicted: set[int] = set()
    for indices in by_label.values():
        drawn = [i for i in indices if molecules[i].source == DRAWN]
        table = [i for i in indices if molecules[i].source == TABLE]
        for i in drawn:
            for j in table:
                if molecules[i].inchikey != molecules[j].inchikey:
                    conflicted.update((i, j))

    return [
        replace(m, status=REVIEW, reasons=[*m.reasons, DRAWN_TABLE_CONFLICT]) if i in conflicted else m
        for i, m in enumerate(molecules)
    ]


def merge_duplicates(molecules: Sequence[Molecule]) -> list[Molecule]:
    """One record per paper and InChIKey, in the order each first appears (see the module docstring)."""
    groups: list[list[Molecule]] = []
    by_key: dict[tuple[str, str], list[Molecule]] = {}
    for molecule in molecules:
        if molecule.inchikey is None:
            groups.append([molecule])
            continue
        key = (molecule.paper_id, molecule.inchikey)
        if key not in by_key:
            by_key[key] = []
            groups.append(by_key[key])
        by_key[key].append(molecule)
    return [group[0] if len(group) == 1 else merge_group(group) for group in groups]


def merge_group(group: Sequence[Molecule]) -> Molecule:
    """Several records of one molecule as one record."""
    best = min(group, key=lambda m: STATUS_RANK[m.status])  # min keeps the first record on a tie
    tabled = next((m for m in group if m.table_id is not None), None)
    confidences = [m.confidence for m in group if m.confidence is not None]
    return replace(
        best,
        label=";".join(_unique(m.label for m in group if m.label)) or None,
        confidence=max(confidences) if confidences else None,
        agreeing_readers=sorted({reader for m in group for reader in m.agreeing_readers}),
        region_id=next((m.region_id for m in group if m.region_id), None),
        table_id=tabled.table_id if tabled else None,
        row=tabled.row if tabled else None,
        reasons=_unique([*(reason for m in group for reason in m.reasons), MERGED_DUPLICATE]),
        candidates=[c for m in group for c in m.candidates],
        provenance={
            "module_version": __version__,
            "inputs": [entry for m in group for entry in m.provenance["inputs"]],
            "reader_versions": {k: v for m in group for k, v in m.provenance["reader_versions"].items()},
        },
    )


def assign_ids(molecules: Sequence[Molecule]) -> list[Molecule]:
    """Give each record a stable molecule_id: paper and InChIKey, else paper and its region or table row."""
    out = [replace(m, molecule_id=molecule_id(m)) for m in molecules]
    repeated = [mid for mid, n in Counter(m.molecule_id for m in out).items() if n > 1]
    if repeated:
        raise ValueError(f"two records share molecule_id {repeated[0]}; check the inputs for repeated table rows")
    return out


def molecule_id(molecule: Molecule) -> str:
    if molecule.inchikey:
        return f"{molecule.paper_id}:{molecule.inchikey}"
    if molecule.source == DRAWN:
        return f"{molecule.paper_id}:region:{molecule.region_id}"
    if molecule.table_id is not None and molecule.row is not None:
        return f"{molecule.paper_id}:table:{molecule.table_id}:{molecule.row}"
    return f"{molecule.paper_id}:tables-line:{molecule.provenance['inputs'][0]['line']}"


# ---- Shared parts -------------------------------------------------------------------------------


def candidate(reader: str, smiles: str | None, keys: Keys | None, error: str | None) -> dict[str, Any]:
    """One read (or table row) as kept in `candidates`: what was given and the key it has, if any."""
    return {"reader": reader, "smiles": smiles, "inchikey": keys.inchikey if keys else None, "error": error}


def provenance(file: InputFile, line: int, reader_versions: dict[str, str]) -> dict[str, Any]:
    """Where a record came from: the input file's name, SHA-256 and line, the reader versions, this module's version."""
    return {
        "module_version": __version__,
        "inputs": [{"file": file.name, "sha256": file.sha256, "line": line}],
        "reader_versions": reader_versions,
    }


def _unique(values: Any) -> list[str]:
    """Values in order of first appearance, without repeats (labels compared by label_key)."""
    seen, out = set(), []
    for value in values:
        if label_key(value) not in seen:
            seen.add(label_key(value))
            out.append(value)
    return out
