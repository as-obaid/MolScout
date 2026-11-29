"""Tests for the reconciliation rules, the merge, the scorecard and the command line.

Every structure is a well-known public drug or a simple reagent.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from reconcile_eval import cli
from reconcile_eval.evaluate import paper_bootstrap, scorecard, wilson_interval
from reconcile_eval.keys import keys_for
from reconcile_eval.records import (
    ABSTAINED,
    ACCEPTED,
    REVIEW,
    InputFile,
    LabelLink,
    TruthRow,
    region_from_record,
    table_from_record,
)
from reconcile_eval.rules import (
    DRAWN_TABLE_CONFLICT,
    MERGED_DUPLICATE,
    NO_AGREEMENT,
    NO_VALID_READ,
    RGROUP_INCOMPLETE,
    STEREO_DISAGREE,
    reconcile,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
READS = InputFile("reads.jsonl", "0" * 64)
TABLES = InputFile("tables.jsonl", "1" * 64)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_KEKULE = "CC(=O)OC1=CC=CC=C1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"
PHENACETIN = "CCOc1ccc(NC(C)=O)cc1"
S_IBUPROFEN = "CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O"
R_IBUPROFEN = "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"
S_NAPROXEN = "COc1ccc2cc(ccc2c1)[C@H](C)C(=O)O"
R_NAPROXEN = "COc1ccc2cc(ccc2c1)[C@@H](C)C(=O)O"
CORE = "CC(=O)Nc1ccc([*:1])cc1"  # R-group core with an open slot


def region(*reads: tuple[str, str | None], region_id: str = "p1-r1", paper: str = "paper_x", error_for: str = "",
           bbox: list[float] | None = None, line: int = 1):
    """A Region from a record in the recognition module's format; `error_for` names a reader that failed."""
    predictions = {
        name: {"raw_smiles": smiles or "", "valid_smiles": bool(smiles),
               "inference_error": "RuntimeError: reader crashed" if name == error_for else None}
        for name, smiles in reads
    }
    record = {"paper_id": paper, "page_id": 1, "region_id": region_id, "bbox": bbox, "predictions": predictions}
    return region_from_record(record, line)


def table_row(smiles: str | None, label: str = "2a", row: int = 0, paper: str = "paper_x"):
    record = {"paper_id": paper, "label": label, "smiles": smiles, "page": 1, "bbox": None, "source": "table",
              "table_id": "p1-t1", "row": row, "status": "accepted", "reasons": [], "confidence": 1.0}
    return table_from_record(record, row + 1)


def one(regions=(), tables=(), links=()):
    """Reconcile and return the only molecule."""
    (molecule,) = reconcile(regions, tables, links, reads_file=READS, tables_file=TABLES)
    return molecule


# ---- Drawings -----------------------------------------------------------------------------------


def test_two_readers_with_the_same_inchikey_are_accepted():
    m = one([region(("molglyph", ASPIRIN), ("molscribe", ASPIRIN_KEKULE), ("molnextr", CAFFEINE))])
    assert m.status == ACCEPTED and m.reasons == []
    assert m.agreeing_readers == ["molglyph", "molscribe"]
    assert m.smiles == keys_for(ASPIRIN).smiles and m.inchikey == keys_for(ASPIRIN).inchikey
    assert m.confidence == pytest.approx(2 / 3, abs=1e-4)
    assert len(m.candidates) == 3  # the outvoted read is kept as evidence


def test_readers_that_share_only_the_skeleton_go_to_review_without_stereo():
    m = one([region(("molglyph", S_IBUPROFEN), ("molscribe", R_IBUPROFEN), ("molnextr", None))])
    assert m.status == REVIEW and m.reasons == [STEREO_DISAGREE]
    assert "@" not in m.smiles
    assert m.inchikey[:14] == keys_for(S_IBUPROFEN).inchikey[:14]


def test_one_valid_read_abstains_and_keeps_the_candidates():
    m = one([region(("molglyph", PARACETAMOL), ("molscribe", "C1CC("), ("molnextr", None))])
    assert m.status == ABSTAINED and m.reasons == [NO_AGREEMENT]
    assert m.smiles is None and m.inchikey is None
    assert [c["smiles"] for c in m.candidates] == [PARACETAMOL, None, "C1CC("]  # reader-name order


def test_three_different_reads_abstain():
    m = one([region(("molglyph", PARACETAMOL), ("molscribe", "Nc1ccc(O)cc1"), ("molnextr", "CC(=O)Nc1ccccc1"))])
    assert m.status == ABSTAINED and m.reasons == [NO_AGREEMENT]


def test_a_tie_between_two_groups_agrees_on_nothing():
    m = one([region(("a", ASPIRIN), ("b", ASPIRIN), ("c", CAFFEINE), ("d", CAFFEINE))])
    assert m.status == ABSTAINED and m.reasons == [NO_AGREEMENT]


def test_no_valid_read_abstains():
    # empty, unreadable, dummy atoms only (no InChIKey), and a crashed reader that still wrote text
    m = one([region(("a", None), ("b", "C1CC("), ("c", "*C(*)=O"), ("d", ASPIRIN), error_for="d")])
    assert m.status == ABSTAINED and m.reasons == [NO_VALID_READ]
    assert m.confidence == 0.0


# ---- Table rows ---------------------------------------------------------------------------------


def test_a_complete_table_row_is_accepted():
    m = one(tables=[table_row(PHENACETIN)])
    assert m.status == ACCEPTED and m.source == "table" and (m.table_id, m.row) == ("p1-t1", 0)


@pytest.mark.parametrize("smiles", [CORE, None, "[R1]c1ccccc1"])
def test_a_table_row_with_an_open_rgroup_abstains(smiles):
    m = one(tables=[table_row(smiles)])
    assert m.status == ABSTAINED and m.reasons == [RGROUP_INCOMPLETE] and m.smiles is None


# ---- Across sources -----------------------------------------------------------------------------


def test_a_drawing_and_a_table_row_with_one_label_and_two_structures_both_go_to_review():
    drawing = region(("a", "CCOc1ccc(N)cc1"), ("b", "CCOc1ccc(N)cc1"), bbox=[0.0, 0.0, 10.0, 10.0])
    link = LabelLink("paper_x", "2B ", 1, None, "p1-r1")  # case and spaces do not matter
    molecules = reconcile([drawing], [table_row(PHENACETIN, label="2b")], [link], reads_file=READS, tables_file=TABLES)
    assert [(m.source, m.status, m.reasons) for m in molecules] == [
        ("drawn", REVIEW, [DRAWN_TABLE_CONFLICT]),
        ("table", REVIEW, [DRAWN_TABLE_CONFLICT]),
    ]


def test_duplicates_merge_by_paper_and_inchikey():
    drawing = region(("a", PARACETAMOL), ("b", PARACETAMOL), bbox=[0.0, 0.0, 10.0, 10.0])
    other_paper = region(("a", PARACETAMOL), ("b", PARACETAMOL), paper="paper_y", line=2)
    molecules = reconcile([drawing, other_paper], [table_row(PARACETAMOL)], [], reads_file=READS, tables_file=TABLES)
    assert len(molecules) == 2  # the two papers stay apart
    merged = next(m for m in molecules if m.paper_id == "paper_x")
    assert merged.status == ACCEPTED and merged.reasons == [MERGED_DUPLICATE]
    assert (merged.region_id, merged.table_id, merged.row, merged.label) == ("p1-r1", "p1-t1", 0, "2a")
    assert [entry["file"] for entry in merged.provenance["inputs"]] == ["reads.jsonl", "tables.jsonl"]


def test_a_drawing_takes_its_label_by_region_id_or_else_by_box_overlap():
    by_id = region(("a", ASPIRIN), ("b", ASPIRIN), region_id="r1", bbox=[0.0, 0.0, 10.0, 10.0])
    by_box = region(("a", CAFFEINE), ("b", CAFFEINE), region_id="r2", bbox=[100.0, 100.0, 200.0, 200.0], line=2)
    far = region(("a", PARACETAMOL), ("b", PARACETAMOL), region_id="r3", bbox=[300.0, 300.0, 310.0, 310.0], line=3)
    links = [
        LabelLink("paper_x", "1", 1, None, "r1"),
        LabelLink("paper_x", "2", 1, [102.0, 98.0, 205.0, 199.0], None),  # overlaps r2 well
        LabelLink("paper_x", "3", 1, [305.0, 305.0, 320.0, 320.0], None),  # overlaps r3 too little
    ]
    labels = {m.region_id: m.label for m in reconcile([by_id, by_box, far], [], links, reads_file=READS)}
    assert labels == {"r1": "1", "r2": "2", "r3": None}


# ---- Scorecard ----------------------------------------------------------------------------------


def test_each_ground_truth_molecule_gets_its_outcome():
    regions = [
        region(("a", ASPIRIN), ("b", ASPIRIN), region_id="found"),
        region(("a", R_IBUPROFEN), ("b", R_IBUPROFEN), region_id="stereo", line=2),
        region(("a", S_NAPROXEN), ("b", R_NAPROXEN), region_id="review", line=3),
        region(("a", PARACETAMOL), ("b", CAFFEINE), region_id="abstained", line=4),
    ]
    truth = [TruthRow("paper_x", s, None, n) for n, s in enumerate(
        [ASPIRIN, S_IBUPROFEN, S_NAPROXEN, PARACETAMOL, PHENACETIN], start=2)]
    card = scorecard(reconcile(regions, reads_file=READS), truth)
    assert [o["outcome"] for o in card["outcomes"]] == [
        "found", "stereo_differs", "in_review", "read_but_abstained", "never_produced",
    ]


def test_scorecard_numbers_on_the_example(tmp_path):
    cli.main(_example_args(tmp_path))
    rows = {r["paper_id"]: r for r in csv.DictReader((tmp_path / "scorecard.csv").open())}
    pooled = rows["all"]
    assert (pooled["truth"], pooled["accepted"], pooled["review"], pooled["abstained"]) == ("9", "5", "3", "3")
    assert (pooled["exact_tp"], pooled["exact_precision"], pooled["exact_recall"], pooled["exact_f1"]) == (
        "3", "0.6000", "0.3333", "0.4286")
    assert (pooled["blind_tp"], pooled["blind_precision"], pooled["blind_recall"], pooled["blind_f1"]) == (
        "4", "0.8000", "0.4444", "0.5714")
    assert [pooled[o] for o in ("found", "stereo_differs", "in_review", "read_but_abstained", "never_produced")] == [
        "3", "1", "2", "1", "2"]
    assert (rows["paper_a"]["exact_precision"], rows["paper_b"]["exact_precision"]) == ("0.5000", "1.0000")


def test_wilson_interval_matches_known_values():
    low, high = wilson_interval(5, 10)
    assert (round(low, 4), round(high, 4)) == (0.2366, 0.7634)
    assert wilson_interval(0, 0) is None


def test_paper_bootstrap_needs_two_papers_and_repeats_with_its_seed():
    assert paper_bootstrap([1], [2]) is None
    first = paper_bootstrap([1, 3, 2], [4, 4, 4])
    assert first == paper_bootstrap([1, 3, 2], [4, 4, 4])
    assert 0.25 <= first[0] <= first[1] <= 0.75


# ---- Command line and files ---------------------------------------------------------------------


def test_reference_smiles_never_reach_an_output(tmp_path):
    reference = json.loads((EXAMPLES / "reads.jsonl").read_text().splitlines()[0])
    spelling = reference["predictions"]["molglyph"]["reference_metrics"]["reference_smiles"]
    cli.main(_example_args(tmp_path))
    for path in tmp_path.iterdir():
        text = path.read_text()
        assert spelling not in text and "reference" not in text, path.name


def test_saved_example_outputs_are_current(tmp_path):
    cli.main(_example_args(tmp_path))
    for name in ("molecules.jsonl", "molecules.csv", "scorecard.csv", "scorecard.md", "outcomes.csv"):
        assert (tmp_path / name).read_text() == (EXAMPLES / "output" / name).read_text(), name


def test_make_example_rewrites_the_inputs_exactly(tmp_path):
    script = EXAMPLES / "make_example.py"
    subprocess.run([sys.executable, str(script), "--out", str(tmp_path)], check=True, capture_output=True)
    for name in ("reads.jsonl", "tables.jsonl", "ground_truth.csv"):
        assert (tmp_path / name).read_bytes() == (EXAMPLES / name).read_bytes(), name


def test_a_bad_input_stops_with_status_2(tmp_path):
    bad = tmp_path / "reads.jsonl"
    bad.write_text('{"paper_id": "paper_x", "predictions": {}}\n')
    with pytest.raises(SystemExit) as stop:
        cli.main(["--reads", str(bad), "--out", str(tmp_path / "out")])
    assert stop.value.code == 2


def _example_args(out: Path) -> list[str]:
    return [
        "--reads", str(EXAMPLES / "reads.jsonl"),
        "--tables", str(EXAMPLES / "tables.jsonl"),
        "--ground-truth", str(EXAMPLES / "ground_truth.csv"),
        "--out", str(out),
    ]
