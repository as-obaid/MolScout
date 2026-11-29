# AAI6630 Phase 2 — Submit-this-module rubric mapping

**This is the recognition/validation module of the sponsor's PDF-to-SMILES pipeline, not the entire group pipeline.** The Assignment 1.4 group report labels module ownership as *proposed, subject to group agreement*.

| Instructor requirement | Evidence in this module | Verification status |
|---|---|---|
| Functional Python implementation | `recognition_validation/{adapters,chemistry,pipeline,cli}.py` | Unit/integration fixtures passed |
| Correct input / output | `docs/INTEGRATION_CONTRACT.md` version 1.0; sample JSONL/CSV | Synthetic evidence saved |
| Pretrained models documented | DECIMER/MolScribe wrappers + MolGlyph bridge interface, README technical methods | Adapter code written; model weights not run in this prepared environment |
| Preprocessing and augmentation | README technical methods | Documented (model-internal transformations; no evaluation-time augmentations) |
| Clean functions and paths | Path arguments; separate adapters, validation, I/O | Automated tests passed |
| At least one test input + output | `examples/synthetic_ethanol.png`, `examples/demo_detections.jsonl`, `examples/demo_output/` | Test fixture, not model accuracy proof |
| Error behavior and human review | Null/invalid, wildcard, abnormal elements, disagreement, reader error flags | Automated tests passed |
| GitHub submission | `GITHUB_SUBMISSION.md` describes shared repo PR | **Not yet uploaded or merged** |
| Integration with team PDF pipeline | JSONL integration contract + CSV adapter | **Requires teammate's real detection manifest and agreed field map** |

## Evidence commands

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python examples/create_demo_evidence.py
```

Do not present the synthetic fixture as pretrained model results. Internal six-paper data and reference SMILES should not be published unless the course/sponsor explicitly authorizes it.
