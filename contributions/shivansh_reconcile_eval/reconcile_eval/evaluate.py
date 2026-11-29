"""Evaluate: score the final molecules against a ground-truth list, and say what happened to each one.

A paper's predictions are its accepted molecules, as in MolScout's default export. They are compared
with the paper's ground truth twice: by the full InChIKey (exact) and by its connectivity block
(stereo-blind). Each paper gets precision, recall and F1, with 95% Wilson intervals for precision and
recall. The pooled row, "all", sums the counts of every paper and adds 95% paper-bootstrap intervals
for all three. The bootstrap resamples whole papers, because molecules from one paper are not
independent. Only papers in the ground truth are scored.

Every ground-truth molecule gets one outcome, the first that applies:

| Outcome | Meaning |
|:--|:--|
| found | an accepted molecule has its InChIKey |
| stereo_differs | an accepted molecule has its connectivity, with other stereo |
| in_review | a review molecule has its connectivity |
| read_but_abstained | a read or table row had its connectivity, but no accepted or review molecule kept it |
| never_produced | no read and no table row had its connectivity |

Ground-truth SMILES that have no InChIKey (unreadable, or with dummy atoms) are left out and
counted. outcomes.csv names ground-truth rows by line number and label only, never by SMILES or key.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from reconcile_eval.keys import Keys, connectivity, keys_for
from reconcile_eval.records import ABSTAINED, ACCEPTED, REVIEW, Molecule, TruthRow

POOLED = "all"
FOUND, STEREO_DIFFERS, IN_REVIEW, READ_BUT_ABSTAINED, NEVER_PRODUCED = OUTCOMES = (
    "found", "stereo_differs", "in_review", "read_but_abstained", "never_produced",
)
MEASURES = ("exact", "blind")  # full InChIKey, connectivity block
Z_95 = 1.959963984540054
BOOTSTRAP_RESAMPLES = 10_000  # as molscout.scoring.stats
BOOTSTRAP_SEED = 6630  # as molscout.scoring.stats

SCORECARD_COLUMNS = (
    "paper_id", "truth", "accepted", "review", "abstained",
    *(f"{m}_{c}" for m in MEASURES for c in (
        "predicted", "tp", "precision", "precision_low", "precision_high",
        "recall", "recall_low", "recall_high", "f1",
        "precision_boot_low", "precision_boot_high", "recall_boot_low", "recall_boot_high",
        "f1_boot_low", "f1_boot_high",
    )),
    *OUTCOMES,
)
OUTCOME_COLUMNS = ("paper_id", "truth_line", "label", "outcome", "molecule_id")


@dataclass(frozen=True)
class TruthMolecule:
    paper_id: str
    line: int
    label: str | None
    keys: Keys


def scorecard(molecules: Sequence[Molecule], truth: Sequence[TruthRow]) -> dict[str, Any]:
    """Per-paper and pooled rows, one outcome per ground-truth molecule, and what was left out."""
    truths, unkeyed = truth_molecules(truth)
    papers = sorted({t.paper_id for t in truths} | {row.paper_id for row in truth})
    by_paper = {p: [m for m in molecules if m.paper_id == p] for p in papers}

    outcomes = [outcome_row(t, by_paper[t.paper_id]) for t in truths]
    rows = [paper_row(p, [t for t in truths if t.paper_id == p], by_paper[p], outcomes) for p in papers]
    return {
        "rows": [*rows, pooled_row(rows)],
        "outcomes": outcomes,
        "unkeyed_truth_lines": unkeyed,
        "unscored_papers": sorted({m.paper_id for m in molecules} - set(papers)),
    }


def truth_molecules(rows: Sequence[TruthRow]) -> tuple[list[TruthMolecule], list[int]]:
    """Keyed ground truth, one per paper and InChIKey (the first line wins), and the lines without a key."""
    seen: set[tuple[str, str]] = set()
    keyed, unkeyed = [], []
    for row in rows:
        keys = keys_for(row.smiles)
        if keys is None:
            unkeyed.append(row.line)
        elif (row.paper_id, keys.inchikey) not in seen:
            seen.add((row.paper_id, keys.inchikey))
            keyed.append(TruthMolecule(row.paper_id, row.line, row.label, keys))
    return keyed, unkeyed


# ---- Outcomes -----------------------------------------------------------------------------------


def outcome_of(truth: TruthMolecule, molecules: Sequence[Molecule]) -> tuple[str, str | None]:
    """The outcome of one ground-truth molecule and the molecule_id it points to (see the module docstring)."""
    def same_skeleton(inchikey: str | None) -> bool:
        return inchikey is not None and connectivity(inchikey) == truth.keys.connectivity

    accepted = [m for m in molecules if m.status == ACCEPTED]
    review = [m for m in molecules if m.status == REVIEW]
    tests = (
        (FOUND, accepted, lambda m: m.inchikey == truth.keys.inchikey),
        (STEREO_DIFFERS, accepted, lambda m: same_skeleton(m.inchikey)),
        (IN_REVIEW, review, lambda m: same_skeleton(m.inchikey)),
        (READ_BUT_ABSTAINED, molecules, lambda m: any(same_skeleton(c["inchikey"]) for c in m.candidates)),
    )
    for name, pool, matches in tests:
        hit = next((m for m in pool if matches(m)), None)
        if hit is not None:
            return name, hit.molecule_id
    return NEVER_PRODUCED, None


def outcome_row(truth: TruthMolecule, molecules: Sequence[Molecule]) -> dict[str, Any]:
    name, molecule_id = outcome_of(truth, molecules)
    return {
        "paper_id": truth.paper_id,
        "truth_line": truth.line,
        "label": truth.label or "",
        "outcome": name,
        "molecule_id": molecule_id or "",
    }


# ---- Scores -------------------------------------------------------------------------------------


def paper_row(paper_id: str, truths: Sequence[TruthMolecule], molecules: Sequence[Molecule],
              outcomes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One paper's counts, rates and Wilson intervals."""
    accepted = [m.inchikey for m in molecules if m.status == ACCEPTED and m.inchikey]
    predicted = {"exact": set(accepted), "blind": {connectivity(k) for k in accepted}}
    expected = {"exact": {t.keys.inchikey for t in truths}, "blind": {t.keys.connectivity for t in truths}}
    row: dict[str, Any] = {
        "paper_id": paper_id,
        "truth": len(truths),
        "accepted": sum(m.status == ACCEPTED for m in molecules),
        "review": sum(m.status == REVIEW for m in molecules),
        "abstained": sum(m.status == ABSTAINED for m in molecules),
    }
    for measure in MEASURES:
        row[f"{measure}_predicted"] = len(predicted[measure])
        row[f"{measure}_tp"] = len(predicted[measure] & expected[measure])
    row.update(rates(row))
    for name in OUTCOMES:
        row[name] = sum(o["paper_id"] == paper_id and o["outcome"] == name for o in outcomes)
    return row


def pooled_row(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The sum of the paper rows, with Wilson intervals and paper-bootstrap intervals."""
    counted = ("truth", "accepted", "review", "abstained", *OUTCOMES,
               *(f"{m}_{c}" for m in MEASURES for c in ("predicted", "tp")))
    pooled: dict[str, Any] = {"paper_id": POOLED, **{c: sum(r[c] for r in rows) for c in counted}}
    pooled.update(rates(pooled))
    for measure in MEASURES:
        tp = [r[f"{measure}_tp"] for r in rows]
        predicted = [r[f"{measure}_predicted"] for r in rows]
        truth = [r["truth"] for r in rows]
        for rate, numerators, denominators in (
            ("precision", tp, predicted),
            ("recall", tp, truth),
            ("f1", [2 * n for n in tp], [p + t for p, t in zip(predicted, truth, strict=True)]),  # 2tp / (pred + truth)
        ):
            low, high = paper_bootstrap(numerators, denominators) or (None, None)
            pooled[f"{measure}_{rate}_boot_low"], pooled[f"{measure}_{rate}_boot_high"] = low, high
    return pooled


def rates(counts: dict[str, Any]) -> dict[str, Any]:
    """Precision, recall and F1 with Wilson intervals, from a row's counts."""
    out: dict[str, Any] = {}
    for measure in MEASURES:
        tp, predicted, truth = counts[f"{measure}_tp"], counts[f"{measure}_predicted"], counts["truth"]
        for rate, total in (("precision", predicted), ("recall", truth)):
            out[f"{measure}_{rate}"] = tp / total if total else None
            out[f"{measure}_{rate}_low"], out[f"{measure}_{rate}_high"] = wilson_interval(tp, total) or (None, None)
        out[f"{measure}_f1"] = 2 * tp / (predicted + truth) if predicted + truth else None
    return out


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion; None without trials.

    Copied from MolCensus (src/molcensus/metrics.py, wilson_interval). It stays inside [0, 1] and
    behaves well near 0 and 1 and for small samples, where the normal approximation does not.
    """
    if trials <= 0:
        return None
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def paper_bootstrap(numerators: Sequence[float], denominators: Sequence[float], *,
                    resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> tuple[float, float] | None:
    """95% percentile interval of sum(numerators) / sum(denominators), resampling papers with replacement.

    Adapted from MolCensus (src/molcensus/metrics.py, paper_bootstrap) to the standard library; the
    resample count and seed are MolScout's (molscout.scoring.stats). None with fewer than two papers,
    since one paper gives no spread. A resample whose denominators sum to 0 is skipped.
    """
    papers = len(numerators)
    if papers < 2:
        return None
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        picks = [rng.randrange(papers) for _ in range(papers)]
        total = sum(denominators[i] for i in picks)
        if total > 0:
            draws.append(sum(numerators[i] for i in picks) / total)
    if not draws:
        return None
    draws.sort()
    return (percentile(draws, 2.5), percentile(draws, 97.5))


def percentile(ordered: Sequence[float], q: float) -> float:
    """The q-th percentile of sorted values, by linear interpolation (numpy's default method)."""
    position = (len(ordered) - 1) * q / 100
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


# ---- Writing ------------------------------------------------------------------------------------


def csv_value(value: Any) -> str:
    """A scorecard cell: rates to four decimals, None as empty."""
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def scorecard_markdown(card: dict[str, Any]) -> str:
    """scorecard.md: the rates and the outcomes as two tables, in percent."""
    rows = card["rows"]
    lines = [
        "# Scorecard",
        "",
        "Predictions are the accepted molecules. Exact compares full InChIKeys; stereo-blind compares their "
        "connectivity blocks. Brackets are 95% Wilson intervals.",
        "",
        "| Paper | Truth | Accepted | Review | Abstained "
        "| Exact P | Exact R | Exact F1 | Blind P | Blind R | Blind F1 |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for r in rows:
        cells = [r["paper_id"], r["truth"], r["accepted"], r["review"], r["abstained"]]
        for m in MEASURES:
            cells += [_pct(r, f"{m}_precision"), _pct(r, f"{m}_recall"), _pct(r, f"{m}_f1", interval=False)]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    pooled = rows[-1]
    lines += [
        "",
        f"Pooled paper-bootstrap intervals ({BOOTSTRAP_RESAMPLES:,} resamples of the papers, seed {BOOTSTRAP_SEED}):",
        "",
        "| Measure | Precision | Recall | F1 |",
        "|:--|--:|--:|--:|",
    ]
    for m, name in zip(MEASURES, ("Exact", "Stereo-blind"), strict=True):
        intervals = (_boot(pooled, f"{m}_{rate}") for rate in ("precision", "recall", "f1"))
        lines.append(f"| {name} | " + " | ".join(intervals) + " |")
    lines += [
        "",
        "## Outcomes of the ground-truth molecules",
        "",
        "| Paper | " + " | ".join(o.replace("_", " ").capitalize() for o in OUTCOMES) + " |",
        "|:--|" + "--:|" * len(OUTCOMES),
    ]
    for r in rows:
        lines.append(f"| {r['paper_id']} | " + " | ".join(str(r[o]) for o in OUTCOMES) + " |")
    if card["unkeyed_truth_lines"]:
        lines += ["", f"Ground-truth lines without an InChIKey, left out: {card['unkeyed_truth_lines']}."]
    if card["unscored_papers"]:
        lines += ["", f"Papers without ground truth, not scored: {', '.join(card['unscored_papers'])}."]
    return "\n".join(lines) + "\n"


def _pct(row: dict[str, Any], name: str, *, interval: bool = True) -> str:
    value = row[name]
    if value is None:
        return "n/a"
    text = f"{100 * value:.1f}"
    if interval and row.get(f"{name}_low") is not None:
        text += f" [{100 * row[f'{name}_low']:.1f}, {100 * row[f'{name}_high']:.1f}]"
    return text


def _boot(row: dict[str, Any], name: str) -> str:
    if row.get(f"{name}_boot_low") is None:
        return "n/a"
    return f"[{100 * row[f'{name}_boot_low']:.1f}, {100 * row[f'{name}_boot_high']:.1f}]"
