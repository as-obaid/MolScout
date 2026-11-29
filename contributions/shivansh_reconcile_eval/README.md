<div align="center">

<h1>MolScout reconciliation and evaluation</h1>

<p>One record per molecule from the readers' answers and the table rows, and a scorecard that traces every true molecule.</p>

<p>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB"></a>
  <a href="https://github.com/rdkit/rdkit"><img alt="RDKit 2026.03.2" src="https://img.shields.io/badge/RDKit-2026.03.2-2370cd"></a>
  <a href="../../LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-2370cd"></a>
</p>

<p><sub>
  Northeastern University · AAI 6630 Applied Computer Vision · Fall 2026 · Instructor Navdeep Singh Dhanjal<br>
  Assignment 2.3, pipeline module · Shivansh Singh · Group: Maljha Fatima Syeda, Muhammad Obaidullah Abdul Salam
</sub></p>

<p>
  <a href="#how-it-fits-molscout">How it fits</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#inputs-and-outputs">Inputs and outputs</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#methods-and-justification">Methods</a> ·
  <a href="#testing-evidence">Testing</a> ·
  <a href="#code-map">Code map</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reconcile-dark.svg">
  <img alt="Three readers' reads of each drawing (MolGlyph, MolScribe, MolNexTR) and MolScout's table rows go into Reconcile, which writes molecules.jsonl and molecules.csv; Evaluate compares them with a ground-truth CSV and writes the scorecard" src="docs/figures/reconcile-light.svg" width="100%">
</picture>

</div>

This module turns the readers' answers for each drawing and the rows of each compound table into one
list of molecules. A read is one reader's SMILES for one drawing. A structure is accepted only when two
readers give the same molecule, or when a table row defines it in full. Otherwise the record goes to
review, or is abstained (kept without a structure), and its reason is written down. Every read stays
in the record as evidence. Given a ground-truth list, the module also scores each paper and gives every
true molecule an outcome: found, sent to review, read but not kept, or never produced.

## How it fits MolScout

MolScout (Obaidullah, 2026a) finds the structure drawings in a paper, reads each one with three
readers, and builds the molecules of its R-group tables with rules or with BioMiner-Instruct (Yan et
al., 2026) ([docs/pipeline.md](../../docs/pipeline.md)). The group's plan
(Assignment 1.4) splits this work into modules that pass shared record files. This module is the last
one. It runs after the reading stage and the table stage.

| Stage | Module and owner | Writes |
|:--|:--|:--|
| Find drawings, link labels, build table rows | MolScout pipeline, Muhammad Obaidullah Abdul Salam | `regions.jsonl`, `molecules_rules.jsonl` |
| Read each drawing with several readers | Recognition module, Maljha Fatima Syeda ([pull request #1](https://github.com/as-obaid/MolScout/pull/1)) | `recognition_results.jsonl` |
| Reconcile and evaluate | This module, Shivansh Singh | `molecules.jsonl`, `molecules.csv`, scorecard |

MolScout already votes on each drawing in [`vote.py`](../../src/molscout/pipeline/vote.py) and checks
its final list in [`finalize.py`](../../src/molscout/pipeline/finalize.py). This module does not replace
them. It applies the group's 1.4 rules to the group's record formats, and it differs in four ways.

- Inputs. It reads the recognition module's records, where reads are keyed by reader name, so it
  works with whichever readers that module runs.
- Agreement. `vote.py` groups reads by skeleton and keeps the winner, removing stereo when the readers
  disagree on it. Here two readers must give the same full InChIKey for a structure to be accepted.
  Agreement on the skeleton alone goes to review.
- Evidence. Each record keeps every read, the readers that agreed, and its provenance: the SHA-256 and
  line of each input record, the reader versions and this module's version.
- Evaluation. MolScout's scorer ([`scoring/papers.py`](../../src/molscout/scoring/papers.py)) compares
  canonical SMILES and reports precision, recall and F1. This module matches by InChIKey, with and without
  stereo, and gives each ground-truth molecule an outcome, so a missed molecule can be traced to the
  step that lost it.

## Quick start

Requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/), as MolScout does. From the
repository root:

```bash
cd contributions/shivansh_reconcile_eval
uv run --extra dev pytest -q
uv run molscout-reconcile --reads examples/reads.jsonl --tables examples/tables.jsonl \
    --ground-truth examples/ground_truth.csv --out examples/output
```

The first `uv run` builds an environment with RDKit 2026.3.2, the version MolScout pins, so InChIKeys
match the rest of the pipeline. Without uv, run `pip install -e ".[dev]"` in a Python 3.11
environment, then the same two commands without `uv run`. The example run prints:

```text
Wrote 11 molecules to examples/output: 5 accepted, 3 review, 3 abstained
Scored 2 papers: exact precision 0.6000, recall 0.3333
```

## Inputs and outputs

Pages are 1-based. Boxes are `[x0, y0, x1, y1]` in PDF points with the origin at the top left, as in
MolScout.

### Reads

`--reads` takes `recognition_results.jsonl` from the recognition module (schema 1.0): one JSON object
per drawing, with each reader's answer under `predictions`. Below is drawing `p2-r1` of the example,
without the fields this module does not read.

```json
{"paper_id": "paper_a", "page_id": 2, "region_id": "p2-r1", "bbox": [80.0, 120.0, 262.0, 212.0],
 "predictions": {
   "molglyph":  {"raw_smiles": "CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O", "inference_error": null},
   "molnextr":  {"raw_smiles": "", "inference_error": "TimeoutExpired: reader timed out after 120 seconds"},
   "molscribe": {"raw_smiles": "CC(C)CC1=CC=C(C=C1)[C@@H](C)C(=O)O", "inference_error": null}}}
```

| Field | Use |
|:--|:--|
| `paper_id`, `region_id` | Required. Together they name a drawing and must be unique |
| `page_id` | The drawing's page |
| `bbox` | The drawing's box, used to find its label (see [Limitations](#limitations-and-integration-notes)) |
| `predictions.<reader>.raw_smiles` | The reader's SMILES; `canonical_smiles` is used when it is empty |
| `predictions.<reader>.inference_error` | A read with an error does not vote |
| `predictions.<reader>.version` | Optional; copied to provenance |

The recognition module's `valid_smiles` flag is not used. Validity is checked again here with RDKit,
so the two modules need not share an RDKit version. The fields `reference_smiles` and
`reference_metrics`, which hold ground truth, are never read.

### Table rows

`--tables` takes MolScout's `molecules_rules.jsonl`: the rules joiner's molecules before the checks
([work directory](../../docs/pipeline.md#work-directory)). Rows with `source` "table" are reconciled.
Rows with `source` "drawn" only lend their `label` to a drawing. Three rows of the example:

```json
{"paper_id": "paper_b", "label": "2b", "smiles": "CCOc1ccc(N)cc1", "page": 1, "bbox": [300.0, 90.0, 470.0, 170.0], "source": "drawn", "table_id": null, "row": null, "status": "accepted", "reasons": [], "confidence": 0.6667, "region_id": "p1-r2"}
{"paper_id": "paper_b", "label": "2b", "smiles": "CCOc1ccc(NC(C)=O)cc1", "page": 1, "bbox": [72.0, 556.0, 540.0, 572.0], "source": "table", "table_id": "p1-t1", "row": 1, "status": "accepted", "reasons": [], "confidence": 1.0}
{"paper_id": "paper_b", "label": "2c", "smiles": "CC(=O)Nc1ccc([*:1])cc1", "page": 1, "bbox": [72.0, 572.0, 540.0, 588.0], "source": "table", "table_id": "p1-t1", "row": 2, "status": "abstained", "reasons": ["R1 cell could not be read"], "confidence": 0.0}
```

The `region_id` on the first row is not written by MolScout 0.1.0. The example has one drawn row with
it and one without, to show both ways a label is found.

### Ground truth

`--ground-truth` is optional. It takes a CSV with `paper_id`, `smiles` and an optional `label`. With it,
the run also writes the scorecard.

```text
paper_id,smiles,label
paper_a,CC(=O)Oc1ccccc1C(=O)O,aspirin
paper_b,CCOc1ccc(NC(C)=O)cc1,2b
```

### Molecules

`molecules.jsonl` holds one record per molecule. `molecules.csv` holds the same records, with lists
joined by `;` and nested fields written as JSON. The first eight columns are MolScout's molecules.csv
columns, in its order.

| Column | Meaning |
|:--|:--|
| `paper_id` | Paper identifier |
| `label` | Compound label from the linking step; empty when none. A merged record joins its labels with `;` |
| `smiles` | The consensus SMILES, in RDKit canonical form. Written without stereo for `stereo_disagree`; empty when abstained |
| `page` | Page number, starting at 1 |
| `bbox` | `x0,y0,x1,y1` in PDF points, origin at the top left: the drawing, or the table row |
| `source` | `drawn` (from a drawing's reads) or `table` (from a table row) |
| `status` | `accepted`, `review` or `abstained`, as in MolScout |
| `confidence` | Agreeing reads divided by readers asked; a table row keeps the table stage's value; 0 when abstained |
| `molecule_id` | `paper_id:InChIKey`, or `paper_id:region:<id>` or `paper_id:table:<table>:<row>` when there is no key |
| `inchikey` | InChIKey of `smiles` |
| `agreeing_readers` | The readers in the winning group |
| `region_id`, `table_id`, `row` | The drawing and the table row the record came from |
| `reasons` | Why the record is not plainly accepted: `stereo_disagree`, `no_agreement`, `no_valid_read`, `rgroup_incomplete`, `drawn_table_conflict`, `merged_duplicate` |
| `candidates` | Every read or table SMILES behind the record: `reader`, `smiles`, `inchikey`, `error` |
| `provenance` | `module_version`; for each input record its `file` name, `sha256` and `line`; `reader_versions` |

The record for compound 2a of the example, where a drawing and a table row gave the same molecule
(candidates and hashes shortened):

```json
{"paper_id": "paper_b", "label": "2a", "smiles": "CC(=O)Nc1ccc(O)cc1", "page": 1, "bbox": [72.0, 90.0, 230.0, 170.0],
 "source": "drawn", "status": "accepted", "confidence": 1.0,
 "molecule_id": "paper_b:RZVAJINKPMORJF-UHFFFAOYSA-N", "inchikey": "RZVAJINKPMORJF-UHFFFAOYSA-N",
 "agreeing_readers": ["molglyph", "molnextr", "molscribe"], "region_id": "p1-r1", "table_id": "p1-t1", "row": 0,
 "reasons": ["merged_duplicate"],
 "candidates": [{"reader": "molnextr", "smiles": "Oc1ccc(NC(C)=O)cc1", "inchikey": "RZVAJINKPMORJF-UHFFFAOYSA-N", "error": null},
                {"reader": "table", "smiles": "CC(=O)Nc1ccc(O)cc1", "inchikey": "RZVAJINKPMORJF-UHFFFAOYSA-N", "error": null}],
 "provenance": {"module_version": "0.1.0",
                "inputs": [{"file": "reads.jsonl", "sha256": "acf40df6...", "line": 8},
                           {"file": "tables.jsonl", "sha256": "22470ffe...", "line": 3, "upstream_status": "accepted", "upstream_reasons": []}],
                "reader_versions": {}}}
```

### Scorecard

With ground truth, the run writes three more files.

- `scorecard.csv`: one row per paper and a pooled row, `all`. It holds the counts by status; for exact
  and stereo-blind matching, the predicted molecules, true positives, precision, recall and F1, with
  95% Wilson intervals and, on the pooled row, 95% paper-bootstrap intervals; and the number of
  ground-truth molecules with each outcome.
- `scorecard.md`: the same as two tables ([example](examples/output/scorecard.md)).
- `outcomes.csv`: one row per ground-truth molecule, `paper_id, truth_line, label, outcome,
  molecule_id`. Ground-truth molecules are named by their line and label, never by SMILES.

## How it works

A read is valid when its reader reported no error and RDKit can turn its SMILES into a whole molecule
with an InChIKey. A SMILES with dummy atoms (`*`, or `[*:1]` for an open R-group slot) has no
InChIKey, so it does not vote. Each drawing and each table row then gets one status:

| Case | Status | Reason |
|:--|:--|:--|
| Two or more valid reads share the full InChIKey | accepted | |
| Otherwise, two or more share only the InChIKey's first block (the skeleton) | review | `stereo_disagree` |
| Otherwise, one valid read, or valid reads that all differ | abstained | `no_agreement` |
| No valid read | abstained | `no_valid_read` |
| A table row whose SMILES is a whole molecule | accepted | |
| A table row with an R-group slot still open, or no readable SMILES | abstained | `rgroup_incomplete` |
| A drawing and a table row with the same label and different InChIKeys | review, both | `drawn_table_conflict` |

The winning group must be the only largest one. When two groups are equally large, as with four readers
split two and two, the readers agree on nothing. An accepted drawing takes the SMILES of the first
agreeing reader in name order. A `stereo_disagree` record takes the shared skeleton with its stereo
removed, since the readers agree on nothing more. An abstained record has no SMILES. Missing chemistry
is not guessed; the reads stay in `candidates` for a person to check.

Confidence is the number of agreeing reads divided by the number of readers asked, counting failed
reads, as in `vote.py`. Two of three readers give 0.67.

A drawing takes its label from the "drawn" row with its `region_id`. MolScout does not write that field
yet. Until it does, a drawing takes the label of the drawn row on the same page whose box overlaps its
own most, if the intersection over union is at least 0.5. Labels compare without case or surrounding
spaces.

Last, records of one paper with the same InChIKey merge into one. The merged record keeps the best
status (accepted, then review, then abstained), the highest confidence, all labels, the readers that
agreed in any of them, the drawing and the table row it joins, and all candidates and provenance. It
gains the reason `merged_duplicate`. Records without an InChIKey never merge. As in `finalize.py`, a
status only moves down, except through this merge.

## Methods and justification

### Identity: canonical SMILES and InChIKey

RDKit parses every SMILES and writes it in canonical form, so `OC(=O)c1ccccc1` and `O=C(O)c1ccccc1`
become the same string. Records are compared by InChIKey, not by that string, because canonical
SMILES can change between RDKit versions while the InChIKey is fixed by the InChI standard (Heller et
al., 2015). The choice of key changes scores. In MolCensus, MolScribe scored 95.9% on the UOB crops by
InChIKey and 87.3% by canonical SMILES, and most of the difference was tautomers (Singh, 2026).
Standard InChI treats some tautomers as one molecule, so matching by InChIKey is slightly lenient
there. RDKit is pinned to MolScout's version, 2026.3.2.

### The stereo-blind key

An InChIKey has three blocks. The first 14 characters encode the connectivity: the skeleton without
stereo. The second block encodes the other layers, stereo among them. The first block is the
stereo-blind key, the same one `vote.py` groups reads by. It separates readers that disagree on stereo
from readers that disagree on the molecule, and it gives the scorecard its stereo-blind columns.

### Reader agreement instead of model confidence

A reader's confidence describes its own decoding, not whether the structure is right, and the readers
report it on different scales or not at all. Agreement between readers built in different ways is a
check across models, and the group measured it twice.

- In MolCensus, on the six course papers, when MolScribe, MolSight and MolGlyph all agreed on a
  drawing, the precision of those answers was 71.4%, against 59.6% for the answers MolScribe was most
  confident about, on the same number of drawings, 59 each. With six papers the 95% paper-bootstrap interval for that
  difference still includes zero, so it shows a direction, not a settled gap. In the same benchmark,
  58% of MolScribe's valid answers that matched no true molecule had a confidence of 0.8 or higher
  (Singh, 2026).
- In Obaidullah's benchmark of six readers on five public crop sets, when all six gave the same answer
  (53.1% of crops), that answer was correct 94.7% of the time (Obaidullah, 2026b).

VERDICT reaches the same conclusion on real documents: agreement between recognition models, with
abstention when they disagree, works better than checking a structure against the image (Guan et al.,
2026). This module asks for two readers rather than all three. In MolCensus, requiring all three kept
59 of 237 drawings, with 71.4% precision and 18.3% recall; two of three kept 119, with 56.0% precision
and 25.6% recall (Singh, 2026). The 1.4 plan chose two, and `MIN_AGREEING` in `rules.py` holds it.

### Training, transfer learning and data augmentation

This stage has no model to train. The pretrained readers (MolGlyph, MolScribe (Qian et al., 2023) and
MolNexTR) run in the recognition module, and this module compares their SMILES with RDKit and fixed rules. There is no
transfer learning or fine-tuning here. Data augmentation does not apply either: it changes images
before a model sees them, and this stage receives text, where any change to a SMILES changes the
molecule. The two thresholds, two agreeing readers and a box overlap of 0.5, are set by hand and named
in `rules.py`.

### Preprocessing

Before the rules run:

1. Each SMILES is stripped of spaces and parsed by RDKit. RDKit's messages are switched off during the
   parse, since unreadable reads are expected input.
2. Validity is checked again rather than taken from the recognition module.
3. Reads with an error, an unreadable SMILES or an open slot are left out of the vote but kept as
   candidates.
4. For a `stereo_disagree` record, RDKit's `RemoveStereochemistry` removes the stereo before the
   SMILES and InChIKey are written.
5. Pages and boxes are checked: a page must be 1 or more, and a box four finite numbers in order.
   Anything else is left empty, as in MolScout's `export.py`.

### Intervals

Per-paper precision and recall get 95% Wilson intervals. They stay between 0 and 1 and behave well for
the small counts one paper gives. The pooled row adds a 95% percentile paper bootstrap: whole papers
are resampled 10,000 times with seed 6630, MolScout's settings, because molecules from one paper share
its drawing style and are not independent. Both functions are adapted from MolCensus
(`src/molcensus/metrics.py`). With fewer than two papers there is no bootstrap interval.

## Testing evidence

The example in [`examples/`](examples) is hand-written. It uses well-known public drugs, so that each
rule fires and each result can be checked by eye. It has two papers. `paper_a` has seven drawings.
`paper_b` has two drawings and a three-row R-group table of 4-substituted acetanilides. The reads and
table rows were chosen by hand. [`examples/make_example.py`](examples/make_example.py) holds those
choices and writes the three input files from them. It fills the derived fields (`canonical_smiles`,
`warnings`, `comparison`, `review_reasons`) with the same logic as the recognition module, and
`python examples/make_example.py` rewrites the committed files exactly.

| Input | What the readers or the table gave | Result |
|:--|:--|:--|
| `paper_a` p1-r1 | Aspirin from all three readers, written three ways | accepted, 3 of 3 |
| `paper_a` p1-r2 | Caffeine from two readers, theophylline from MolNexTR | accepted, 2 of 3 |
| `paper_a` p1-r3 | Paracetamol, 4-aminophenol and acetanilide | abstained, `no_agreement` |
| `paper_a` p2-r1 | (S)-ibuprofen, (R)-ibuprofen, and a MolNexTR timeout | review, `stereo_disagree` |
| `paper_a` p2-r2 | (R)-naproxen twice, (S)-naproxen once | accepted, the (R) form |
| `paper_a` p2-r3 | An empty read, an unreadable one, and one of dummy atoms only | abstained, `no_valid_read` |
| `paper_a` p2-r4 | Benzoic acid from all three, a reagent not in the ground truth | accepted |
| `paper_b` p1-r1 and table row 0 | Paracetamol from all three readers and from the table, label 2a found by box | accepted, one merged record |
| `paper_b` p1-r2 and table row 1 | 4-Ethoxyaniline twice and phenacetin once; the table gives phenacetin for 2b | review, both, `drawn_table_conflict` |
| `paper_b` table row 2 | The core with R1 still open | abstained, `rgroup_incomplete` |

The command in [Quick start](#quick-start) wrote these records to
[`examples/output/molecules.csv`](examples/output/molecules.csv):

| Paper | From | Label | SMILES | Status | Confidence | Agreeing readers | Reasons |
|:--|:--|:--|:--|:--|--:|:--|:--|
| paper_a | p1-r1 | | `CC(=O)Oc1ccccc1C(=O)O` | accepted | 1.0 | molglyph;molnextr;molscribe | |
| paper_a | p1-r2 | | `Cn1c(=O)c2c(ncn2C)n(C)c1=O` | accepted | 0.6667 | molglyph;molscribe | |
| paper_a | p1-r3 | | | abstained | 0.0 | | no_agreement |
| paper_a | p2-r1 | | `CC(C)Cc1ccc(C(C)C(=O)O)cc1` | review | 0.6667 | molglyph;molscribe | stereo_disagree |
| paper_a | p2-r2 | | `COc1ccc2cc([C@@H](C)C(=O)O)ccc2c1` | accepted | 0.6667 | molglyph;molscribe | |
| paper_a | p2-r3 | | | abstained | 0.0 | | no_valid_read |
| paper_a | p2-r4 | | `O=C(O)c1ccccc1` | accepted | 1.0 | molglyph;molnextr;molscribe | |
| paper_b | p1-r1, p1-t1 row 0 | 2a | `CC(=O)Nc1ccc(O)cc1` | accepted | 1.0 | molglyph;molnextr;molscribe | merged_duplicate |
| paper_b | p1-r2 | 2b | `CCOc1ccc(N)cc1` | review | 0.6667 | molglyph;molscribe | drawn_table_conflict |
| paper_b | p1-t1 row 1 | 2b | `CCOc1ccc(NC(C)=O)cc1` | review | 1.0 | | drawn_table_conflict |
| paper_b | p1-t1 row 2 | 2c | | abstained | 0.0 | | rgroup_incomplete |

The scorecard ([`examples/output/scorecard.md`](examples/output/scorecard.md)), in %, with 95% Wilson
intervals:

| Paper | Truth | Accepted | Review | Abstained | Exact P | Exact R | Exact F1 | Blind P | Blind R | Blind F1 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| paper_a | 6 | 4 | 1 | 2 | 50.0 [15.0, 85.0] | 33.3 [9.7, 70.0] | 40.0 | 75.0 [30.1, 95.4] | 50.0 [18.8, 81.2] | 60.0 |
| paper_b | 3 | 1 | 2 | 1 | 100.0 [20.7, 100.0] | 33.3 [6.1, 79.2] | 50.0 | 100.0 [20.7, 100.0] | 33.3 [6.1, 79.2] | 50.0 |
| all | 9 | 5 | 3 | 3 | 60.0 [23.1, 88.2] | 33.3 [12.1, 64.6] | 42.9 | 80.0 [37.6, 96.4] | 44.4 [18.9, 73.3] | 57.1 |

And the outcome of each ground-truth molecule ([`examples/output/outcomes.csv`](examples/output/outcomes.csv)):

| Paper | Ground truth | Outcome | Why |
|:--|:--|:--|:--|
| paper_a | aspirin | found | accepted, 3 of 3 |
| paper_a | caffeine | found | accepted, 2 of 3 |
| paper_a | paracetamol | read_but_abstained | MolGlyph read it, but no second reader agreed |
| paper_a | (S)-ibuprofen | in_review | the readers split on stereo |
| paper_a | (S)-naproxen | stereo_differs | accepted with the wrong stereo |
| paper_a | metformin | never_produced | no drawing or table row gave it |
| paper_b | 2a | found | drawing and table agree |
| paper_b | 2b | in_review | drawing and table disagree |
| paper_b | 2c | never_produced | the table row left R1 open |

These numbers are what the rules should give. In `paper_a`, exact precision is 2 of 4. Aspirin and
caffeine are right, naproxen has the wrong stereo, and benzoic acid is a reagent. Stereo-blind precision
is 3 of 4, because naproxen's skeleton is right. With two papers, the bootstrap intervals in
`scorecard.md` are wide or collapse to a point, as they should.

[`tests/test_reconcile.py`](tests/test_reconcile.py) holds 21 tests. They cover each rule, ties, the
merge, both ways of finding a label, every outcome, the example's scorecard numbers, the interval
functions, and a bad input. They also check that the saved outputs match a fresh run, that
`make_example.py` rewrites the inputs exactly, and that the reference SMILES planted in the example's
reads never reach an output file. The run, saved in
[`examples/test_results.txt`](examples/test_results.txt):

```text
tests/test_reconcile.py::test_two_readers_with_the_same_inchikey_are_accepted PASSED [  4%]
tests/test_reconcile.py::test_readers_that_share_only_the_skeleton_go_to_review_without_stereo PASSED [  9%]
tests/test_reconcile.py::test_one_valid_read_abstains_and_keeps_the_candidates PASSED [ 14%]
...
tests/test_reconcile.py::test_make_example_rewrites_the_inputs_exactly PASSED [ 95%]
tests/test_reconcile.py::test_a_bad_input_stops_with_status_2 PASSED     [100%]

============================== 21 passed in 0.47s ==============================
```

## Code map

```
contributions/shivansh_reconcile_eval/
  reconcile_eval/
    records.py     input and output records, reading and writing files, SHA-256 of inputs
    keys.py        RDKit parsing, canonical SMILES, InChIKey and its first block
    rules.py       the rules, label linking, the conflict check, the merge, molecule IDs
    evaluate.py    per-paper and pooled scores, Wilson and bootstrap intervals, outcomes, scorecard.md
    cli.py         the molscout-reconcile command
  tests/test_reconcile.py    21 tests on the rules, the scorecard, the command and the example
  examples/                  make_example.py and the inputs it writes, the saved outputs, the test run
  docs/figures/              the diagram above, light and dark
  pyproject.toml             package, RDKit pin, command entry point, pytest settings
```

Each file starts with a docstring that states its rules in full. `rules.py` and `evaluate.py` hold the
tables of this README in their docstrings, so the code and the documentation can be checked side by
side.

## Limitations and integration notes

For Assignment 2.4, when the modules are joined:

- `region_id` on drawn rows. MolScout's `Molecule` records ([`schema.py`](../../src/molscout/pipeline/schema.py))
  have no `region_id`. Until the linking step writes it on "drawn" rows, a drawing's label is found by
  box overlap. That needs the reads' `bbox` in PDF points, MolScout's unit. The recognition module's
  contract allows pixels, so the group must fix PDF points. One field on drawn rows would remove the
  overlap step.
- Region IDs. The recognition module must read the crops in MolScout's `regions.jsonl`, so that its
  `region_id` values (`p3-r2`) are MolScout's.
- Reference SMILES. This module never reads or copies `reference_smiles`, and a test checks this. The
  recognition module copies it into its own output when its input has it. For the six internal
  papers, run that module without references and leave scoring to this one.
- Table statuses. A table row MolScout put in review is accepted here when its SMILES is a whole
  molecule, as the 1.4 rule says. MolScout's status and reasons are kept in provenance. The group
  should decide whether MolScout's review should stand.
- Not done yet. The module has run only on the example, not on real pipeline output. Outcomes say
  whether a molecule was read, not whether detection or reading lost it; that needs ground-truth
  boxes. Labels are compared by text, without MolScout's handling of prefixes such as "Compd.". Rows
  with `source` "name" or "32b" are not read. MolScout has no CI workflow, so the tests run locally.

## References

- Guan, Y., et al. (2026). VERDICT: Agreement beats pixel-space verification in real-document OCSR.
  arXiv:2608.22183.
- Heller, S. R., et al. (2015). InChI, the IUPAC International Chemical Identifier. *Journal of
  Cheminformatics*, 7. https://doi.org/10.1186/s13321-015-0068-4
- Obaidullah, M. (2026a). MolScout: Molecules from chemistry papers as canonical SMILES (version
  0.1.0) [Software]. https://github.com/as-obaid/MolScout
- Obaidullah, M. (2026b). Baseline benchmark: Extracting SMILES from scientific papers [Weights &
  Biases report]. MolScout project.
- Qian, Y., et al. (2023). MolScribe: Robust molecular structure recognition with image-to-graph
  generation. *Journal of Chemical Information and Modeling*, 63(7).
  https://doi.org/10.1021/acs.jcim.2c01480
- Singh, S. (2026). MolCensus: Benchmarking optical chemical structure recognition on whole papers
  [Software]. https://github.com/meshivanshsinghh/MolCensus
- Yan, J., et al. (2026). BioMiner: A multi-modal system for automated mining of protein-ligand
  bioactivity data from literature. arXiv:2604.21508.
