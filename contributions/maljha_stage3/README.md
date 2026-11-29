# MolScout Phase 2 — Molecular Recognition & Validation Module

**Assigned role (proposed in AAI6630 Assignment 1.4):** Maljha Fatima Syeda — recognition model wrappers, RDKit SMILES canonicalization, cross-reader comparison, error/review flags; joint evaluation and integration with team members. Role allocation is subject to the group's approval.

**Sponsor alignment:** BioMiner/BioVista/public-versus-internal benchmarking and custom extraction of molecular SMILES from scientific PDFs. This folder is **one integrated module** in the team's larger PDF-to-SMILES application. It takes *detected molecule crops*, not PDFs, because PDF rendering, molecule region detection, and table enumeration belong to the other proposed group module. This separation permits independent tests and shared pipeline integration.

## Input → processing → output

Input is `detections.jsonl`: one JSON record per candidate molecule region from a PDF, supplied by the PDF/detection teammate. Each record contains the required keys `paper_id`, `page_id`, `region_id`, `crop_path` and optional `bbox`, `detection_confidence`, `reference_smiles`.

Example (illustrative, not a measured extraction):

```json
{"paper_id":"paper_19","page_id":5,"region_id":"mol_001","crop_path":"crops/mol_001.png","bbox":[50,70,300,250],"detection_confidence":0.91}
```

Output (one row per region):

- `recognition_results.jsonl`: provenance keys, one prediction per reader, raw SMILES, RDKit validity, canonical isomeric and non-stereo SMILES, warnings/errors, timing, model agreement, and review reasons.
- `recognition_results.csv`: flattened reviewer-friendly output.
- `summary.json`: total crops, valid predictions by model, review count.
- If input has **verified** `reference_smiles`, also computes stereo-aware and stereo-agnostic exact matches and Morgan-fingerprint Tanimoto similarity. Without a reference, no molecular accuracy is claimed.

Each region retains `paper_id`, `page_id`, `region_id`; these are the **version 1.0 integration keys** specified in the group report. Schema fields described in `docs/INTEGRATION_CONTRACT.md`.

## Repository layout

```text
modules/recognition_validation/          # Place this entire folder into shared group repo
├── recognition_validation/
│   ├── __init__.py
│   ├── adapters.py                  # model wrappers; external reader bridge
│   ├── chemistry.py                 # RDKit validity, canonicalization, reference scores
│   ├── pipeline.py                  # input records → model predictions → JSONL/CSV
│   └── cli.py                       # reusable command-line entry point
├── examples/
│   ├── synthetic_ethanol.png        # synthetic molecule drawing made by RDKit
│   ├── demo_detections.jsonl        # synthetic input manifest
│   ├── demo_output/                 # real tested module output, mocked recognizers
│   └── create_demo_evidence.py
├── tests/test_recognition.py
├── docs/INTEGRATION_CONTRACT.md
├── GITHUB_SUBMISSION.md
├── requirements.txt
├── requirements-decimer.txt
├── requirements-molscribe.txt
└── README.md
```

## Quickstart (VS Code terminal or Python notebook)

From inside this module directory (the directory containing this README):

```bash
python -m pip install -e ".[test]"
python -m pytest -q tests
python examples/create_demo_evidence.py
```

The *synthetic test* uses a genuine RDKit-generated ethanol image and fake readers returning `OCC` and `CCO`. This tests file inputs, full export, validation and agreement; it **does not evaluate pretrained model accuracy**. See the saved output in `examples/demo_output`.

For actual DECIMER inference (first install the model-specific dependency in a compatible runtime):

```bash
python -m pip install -r requirements-decimer.txt
python -m recognition_validation.cli \
  --detections /path/to/detections.jsonl \
  --crop-root /path/to/detected-crops \
  --output /path/to/results \
  --models decimer
```

For MolScribe, install its implementation and compatible PyTorch, supply a checkpoint:

```bash
python -m recognition_validation.cli \
  --detections /path/to/detections.jsonl \
  --crop-root /path/to/detected-crops \
  --output /path/to/results \
  --models molscribe \
  --molscribe-checkpoint /path/to/swin_base_char_aux_1m.pth
```

For both readers, use `--models both`. The CLI does not require changing paths in source code.

For **MolGlyph or another existing team reader**, use a bridge Python script printing exactly one JSON object `{ "smiles": "..." }` to stdout. This avoids assuming an unavailable MolGlyph API. Once the team's real MolGlyph inference method is confirmed:

```bash
python -m recognition_validation.cli \
  --detections /path/to/detections.jsonl \
  --crop-root /path/to/detected-crops \
  --output /path/to/results \
  --models none \
  --external molglyph=/path/to/actual_molglyph_bridge.py
```

**No actual MolGlyph bridge is included**. An external-reader interface is implemented and tested; connecting the team's model still requires its installed API and checkpoint. Similarly, this module does not claim that our tests ran actual DECIMER or MolScribe weights.

## Technical methods and design rationale

| Requirement | Implementation / decision |
|---|---|
| Pretrained models | DECIMER and MolScribe adapters; optional external MolGlyph bridge. Existing training avoids costly training on the small PDF collection. The group BioVista benchmark provisionally favored MolGlyph for journal figures; this implementation supports alternative readers without implying they are universally best. |
| Transfer learning | Uses **pretrained inference**, **not fine-tuning**. No training step or new model weights are claimed. |
| Preprocessing | Input is a valid image crop from the detector. The module passes that crop to the selected model; any resizing, normalization, and conversion are performed by the model's own inference API. No destructive binarization is applied by this module. |
| Data augmentation | **None** for evaluation/inference: flipping or arbitrary rotation could alter chemical stereochemistry or bond interpretation. Augmentation is a future training study, not an implemented method. |
| Chemistry check | RDKit syntax parsing, stereoisomer-aware canonical SMILES, stereo-agnostic canonical SMILES, wildcard/disconnected/uncommon-element flags. |
| Evaluation | Ground-truth strict/no-stereo exact matches and Morgan Tanimoto when reference provided. Canonical agreement among models is **not** ground-truth accuracy. |
| Error handling | Records per-reader failures instead of losing the whole batch; flags ambiguous predictions for review. |
| Reproducibility | Explicit input/output contract, model/checkpoint selection via CLI, automated tests, synthetic example, no hardcoded local paths. Record actual model package/weights and device in a benchmark run log. |

## Testing evidence

`python -m pytest -q tests` → **10 passed** in the prepared environment. Tested parsing/canonicalization, invalid-structure and wildcard flags, ground-truth scoring, both-reader agreement, disagreement flags, missing crops, duplicate ID rejection, external-reader integration, and JSONL/CSV export.

**Sample input:** `examples/synthetic_ethanol.png`, generated directly from `CCO` with RDKit. Its `demo_detections.jsonl` specifies a single region and a known reference SMILES `CCO`.

**Saved test output:** `examples/demo_output/recognition_results.jsonl`. Two *scripted fixture readers* return `OCC` and `CCO`; RDKit canonicalizes both to `CCO`, marks both valid, reports `strict_exact: true`, and records `same_canonical_smiles: true`. These are I/O and chemistry validation checks, not genuine ML inference measurements.

**Real-model evidence already available separately:** The class Colab experiment on six internal PDFs produced 233 crops, 216/233 valid MolScribe strings, and 201/233 valid DECIMER strings, with a W&B comparison run. Those are earlier exploratory experiments; they do **not** verify this new module was executed with pretrained model weights. Keep these datasets/large outputs out of git and link them in the final group report instead.

## GitHub / group collaboration

See [`GITHUB_SUBMISSION.md`](GITHUB_SUBMISSION.md) for exact Git and VS Code steps. The group report names the shared repository `as-obaid/MolScout` (branch `benchmark`). Do **not** create a separate repository instead of contributing to the group repository unless the instructor or team explicitly requests one. Get branch permissions from your teammate. Use a feature branch and PR if the shared branch is protected.

## Current limits (do not claim these as completed)

- The module starts from **detected crops**; it is not by itself the full PDF ingestion/detection workflow.
- Full-model inference against the group's current repo/checkpoints needs an integration run.
- MolGlyph bridge is a documented extension interface, not implemented inference.
- R-group enumeration and compound-table matching are another proposed module.
- SMILES validity and reader agreement cannot establish molecular accuracy without verified references.

## MolCensus comparison and why this contribution is different

Shivansh Singh's [MolCensus](https://github.com/meshivanshsinghh/MolCensus) demonstrates good separation of PDF preparation, detection, recognition, scoring, configuration, tests, and private data. This module follows those reproducibility practices **without copying its implementation**. See [docs/MOLCENSUS_REFERENCE_AND_SCOPE.md](docs/MOLCENSUS_REFERENCE_AND_SCOPE.md) for a requirement-by-requirement comparison.

### Integrating a teammate's detection CSV

Upstream detectors may export CSV instead of JSONL; field names vary. The adapter converts an explicit mapping without assuming another repository's internal schema:

```bash
python -m recognition_validation.manifest \
  --csv /path/to/crops_index.csv \
  --out /path/to/detections.jsonl \
  --paper-col paper_id --page-col page_id \
  --region-col region_id --path-col crop_path
```

If teammates use different column names, change the four `--*-col` options; use `--confidence-col` and `--bbox-col` if available (bbox must be serialized as a JSON 4-number array). Then run `python -m recognition_validation.cli ...` as above.

### Continuous integration

The included `.github/workflows/recognition-module-tests.yml` runs tests and the synthetic demonstration on GitHub Actions. **GitHub only recognizes workflows under the shared repository's top-level `.github/workflows/` directory**. When contributing this module as `modules/recognition_validation/`, copy the workflow file to the group's repository-root `.github/workflows/` separately, with teammate approval.

### Sponsor / academic scope guardrails

The sponsor's deliverables are (1) benchmark testing of BioMiner/BioVista on public and internal datasets and (2) custom Python PDF-to-SMILES extraction using Claude + VS Code. This contribution addresses your **assigned recognition/validation module** of the group system; it does not replace the upstream PDF detector or falsely claim a full end-to-end system has been validated. The code consumes the group's PDF detector output and produces auditable SMILES records. Claude Code may be used during development; no Claude model call or autonomous agent is falsely claimed as implemented here.
