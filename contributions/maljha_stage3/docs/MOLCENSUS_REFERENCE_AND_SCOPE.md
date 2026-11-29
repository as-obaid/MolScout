# Alignment with MolCensus and the AAI6630 sponsor's deliverables

Reference reviewed: <https://github.com/meshivanshsinghh/MolCensus> (public project by Shivansh Singh). The purpose is to follow proven engineering habits **without copying third-party code or replacing the group's assigned modules**.

| MolCensus | MolScout Phase 2 contribution (this repository folder) |
|---|---|
| `src/molcensus/` separated implementation | `recognition_validation/` distinct model adapters, chemistry, pipeline, CLI, manifest adapter |
| `run_pipeline.py` orchestrates full PDF pipeline | Recognition module is **called by** full-PDF orchestrator after region detection |
| Document render + MolDetV2 crops | Upstream teammate supplies `paper_id/page_id/region_id/crop_path` |
| Model readers with separate runtimes | MolScribe and DECIMER wrappers; trusted external bridge for other installed readers, including MolGlyph |
| Scoring and reports | RDKit validity, stereo-aware and relaxed exact match **only with verified reference SMILES**, Morgan Tanimoto, model disagreement flags |
| Unit tests on pushes | `tests/` plus optional GitHub Actions at repository-root `.github/workflows/` |
| No internal PDFs or private answer key committed | Only synthetic RDKit image and fixture predictions committed; `.gitignore` excludes private inputs and weights |
| Docs and reproducible run steps | `README.md`, `docs/INTEGRATION_CONTRACT.md`, `GITHUB_SUBMISSION.md` |

## Sponsor requirements covered through the entire group (not by this single module)

- **Benchmark testing:** Earlier Assignment 1.4 measured public BioVista crops and internal PDFs. This code supports reference comparisons from those evaluations; it does **not** claim BioMiner evaluation is repeated automatically.
- **Custom extraction code:** The shared team's overall application should accept PDF input; the proposed PDF detection and table branches are owned by teammates, this module consumes their crops and returns SMILES evidence.
- **Agentic AI (Claude + VS Code):** Use Claude Code for implementation/test iteration and, if the group approves, an agent-assisted exception-review stage in the *orchestrator*. A Claude API/automatic review agent is **not implemented in this module**; do not claim otherwise. Claude assistance is not proof of trained weights.

## The main rubric's acceptance test

1. Receive a real `detections.jsonl` from the group's detector (or adapt a detection CSV with `recognition_validation.manifest`).
2. Run one configured pretrained recognizer in the appropriate Python environment on the supplied crops.
3. Export `recognition_results.jsonl`, CSV, and `summary.json`, preserving stable source IDs.
4. If verified reference SMILES exists, compare stereo-aware/agnostic correctness; otherwise output validity and review warnings only.
5. Run `pytest` and include synthetic demonstration evidence in GitHub. Real-model integration still needs to be run and documented before claiming end-to-end success.

## GitHub safety

Do not push six internal course PDFs, confidential target SMILES, internal crop images, academic answer key, W&B token, Claude token, or pretrained model weights without explicit permission. Keep paper-level private predictions local and publish aggregate metrics only if allowed by course/sponsor policy.
