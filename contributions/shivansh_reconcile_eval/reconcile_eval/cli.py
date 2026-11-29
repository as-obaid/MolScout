"""Command line: reconcile reads and table rows into molecules, then score them when ground truth is given.

    molscout-reconcile --reads recognition_results.jsonl --tables molecules_rules.jsonl \
        --ground-truth truth.csv --out out/

Writes molecules.jsonl and molecules.csv to --out, and with --ground-truth also scorecard.csv,
scorecard.md and outcomes.csv. A bad input stops the run with exit status 2 and a message naming the
file and line.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from reconcile_eval.evaluate import OUTCOME_COLUMNS, SCORECARD_COLUMNS, csv_value, scorecard, scorecard_markdown
from reconcile_eval.records import (
    MOLECULE_COLUMNS,
    STATUSES,
    Molecule,
    input_file,
    load_regions,
    load_tables,
    load_truth,
    molecule_row,
    write_csv,
    write_jsonl,
)
from reconcile_eval.rules import reconcile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="molscout-reconcile",
        description="Reconcile reads and table rows into one record per molecule, and score them.",
    )
    parser.add_argument("--reads", type=Path, required=True,
                        help="recognition_results.jsonl from the recognition module")
    parser.add_argument("--tables", type=Path, help="MolScout's molecules_rules.jsonl: table rows and drawing labels")
    parser.add_argument("--ground-truth", type=Path, help="CSV with paper_id and smiles; adds the scorecard")
    parser.add_argument("--out", type=Path, required=True, help="folder for the output files")
    args = parser.parse_args(argv)

    try:
        molecules = run_reconcile(args.reads, args.tables)
        write_molecules(args.out, molecules)
        print(f"Wrote {len(molecules)} molecules to {args.out}: {status_summary(molecules)}")
        if args.ground_truth:
            card = scorecard(molecules, load_truth(args.ground_truth))
            write_scorecard(args.out, card)
            pooled = card["rows"][-1]
            print(f"Scored {len(card['rows']) - 1} papers: exact precision {csv_value(pooled['exact_precision'])}, "
                  f"recall {csv_value(pooled['exact_recall'])}")
    except (OSError, ValueError) as err:
        parser.exit(2, f"{parser.prog}: {err}\n")
    return 0


def run_reconcile(reads_path: Path, tables_path: Path | None) -> list[Molecule]:
    """Load the inputs and reconcile them."""
    table_rows, label_links = load_tables(tables_path) if tables_path else ([], [])
    return reconcile(
        load_regions(reads_path),
        table_rows,
        label_links,
        reads_file=input_file(reads_path),
        tables_file=input_file(tables_path) if tables_path else None,
    )


def write_molecules(out: Path, molecules: list[Molecule]) -> None:
    write_jsonl(out / "molecules.jsonl", molecules)
    write_csv(out / "molecules.csv", MOLECULE_COLUMNS, (molecule_row(m) for m in molecules))


def write_scorecard(out: Path, card: dict) -> None:
    write_csv(out / "scorecard.csv", SCORECARD_COLUMNS,
              ([csv_value(row.get(c)) for c in SCORECARD_COLUMNS] for row in card["rows"]))
    write_csv(out / "outcomes.csv", OUTCOME_COLUMNS,
              ([csv_value(row[c]) for c in OUTCOME_COLUMNS] for row in card["outcomes"]))
    (out / "scorecard.md").write_text(scorecard_markdown(card), encoding="utf-8")


def status_summary(molecules: list[Molecule]) -> str:
    counts = Counter(m.status for m in molecules)
    return ", ".join(f"{counts[s]} {s}" for s in STATUSES)


if __name__ == "__main__":
    raise SystemExit(main())
