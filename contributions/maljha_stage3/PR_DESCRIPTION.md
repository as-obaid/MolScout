## PR title
feat(stage3): add independently tested reader validation module (Maljha)

## Summary
- Non-disruptive, separately contained contribution under `contributions/maljha_stage3/`.
- Canonicalize and validate candidate SMILES, compare reader output, emit auditable JSONL and CSV, and flag uncertain regions.
- Provide a detector CSV-to-detections.jsonl adapter and synthetic fixture-based unit tests.
- No changes to existing MolScout stage 1/2/4/5/6/7 modules.

## Validation
From the PR folder after dependencies are available:
```
python -m pip install -e '.[test]'
python -m pytest -q tests
```

## Integration contract questions for maintainers
Confirm page indexing, region_id, bbox point-versus-pixel units, crop path resolution and the expected `reads.jsonl` schema before wiring into the team's main CLI. The current isolated module emits `recognition_results.jsonl`, not the final MolScout team file name.

## Scope limitations
The included adapters do not claim MolGlyph checkpoint inference is automatically configured. The example tests use mocked model predictions; real GPU and model checkpoints must be verified separately. No private PDFs or answers have been committed.
