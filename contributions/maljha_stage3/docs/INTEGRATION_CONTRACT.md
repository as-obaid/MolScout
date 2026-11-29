# Module integration contract — 1.0

**Upstream:** PDF rendering and molecule region detection. **This module:** recognize each crop, validate chemistry, compare readers, and emit review signals. **Downstream:** scaffold/R-group table reconciliation and final paper/page exports.

One UTF-8 JSON object per line in `detections.jsonl`:

| Key | Type | Required | Notes |
|---|---|---|---|
| `paper_id` | string | yes | stable ID across entire PDF |
| `page_id` | string or integer | yes | page number or ID; preserve original |
| `region_id` | string | yes | unique within paper/page |
| `crop_path` | string | yes | absolute or relative to JSONL directory / `--crop-root` |
| `bbox` | array of 4 numbers | no | in pixels; `[x0,y0,x1,y1]` unless upstream contract specifies otherwise |
| `detection_confidence` | float | no | `[0,1]`; below 0.5 yields review flag |
| `reference_smiles` | string | no | verified ground truth only; never inferred from model outputs |

Output `recognition_results.jsonl` has the same ID keys plus a nested `predictions` object keyed by reader name. Every reader contains `raw_smiles`, `valid_smiles`, `canonical_smiles`, `canonical_no_stereo`, `warnings`, `inference_error`, `elapsed_seconds`, and `reference_metrics` (null without ground truth). `comparison.same_canonical_smiles` is null if not comparable. `review_reasons` contain explicit quality flags.

**Important:** The optional `reference_smiles` is for **evaluation**, not for model prompting. Model predictions do not read it. Teammates must agree on stable region IDs, bbox units, path conventions and checkpoint choices before merging. The module does not automatically replace multiple uncertain predictions with one selected answer.
