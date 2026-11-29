"""MolScout Phase 2: crop-level molecular recognition and chemical validation."""
from .chemistry import inspect_smiles, compare_to_reference
from .pipeline import process_records, run_from_jsonl
__version__ = "0.1.0"
__all__ = ["inspect_smiles", "compare_to_reference", "process_records", "run_from_jsonl"]
