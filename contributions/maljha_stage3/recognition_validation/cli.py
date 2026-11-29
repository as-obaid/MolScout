"""Command line entry point; use `python -m recognition_validation.cli --help`."""
from __future__ import annotations
import argparse
from pathlib import Path
from .adapters import DECIMERRecognizer, MolScribeRecognizer, ExternalBridgeRecognizer
from .pipeline import run_from_jsonl


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MolScout crop-to-SMILES recognition/validation module")
    p.add_argument("--detections", type=Path, required=True, help="Teammate detection JSONL input")
    p.add_argument("--output", type=Path, required=True, help="Directory for outputs")
    p.add_argument("--crop-root", type=Path, help="Optional base directory for relative crop paths")
    p.add_argument("--models", default="decimer", choices=["none", "decimer", "molscribe", "both"],
                   help="Built-in pretrained models")
    p.add_argument("--molscribe-checkpoint", type=Path, help="Local MolScribe model checkpoint")
    p.add_argument("--device", default=None, help="Torch device for MolScribe")
    p.add_argument("--external", action="append", default=[], metavar="NAME=BRIDGE_PY",
                   help="Optional installed MolGlyph/other model bridge; repeatable")
    args = p.parse_args(argv)
    reader_names = ["decimer", "molscribe"] if args.models == "both" else ([] if args.models == "none" else [args.models])
    readers = []
    for name in reader_names:
        if name == "decimer":
            readers.append(DECIMERRecognizer())
        else:
            if args.molscribe_checkpoint is None:
                p.error("--molscribe-checkpoint required for MolScribe")
            readers.append(MolScribeRecognizer(args.molscribe_checkpoint, args.device))
    for spec in args.external:
        if "=" not in spec or not spec.split("=", 1)[0]:
            p.error("--external must use NAME=BRIDGE_PY")
        label, script = spec.split("=", 1)
        readers.append(ExternalBridgeRecognizer(label, Path(script)))
    summary = run_from_jsonl(args.detections, args.output, readers, args.crop_root)
    print(f"Wrote {summary['regions']} region records to {args.output}")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
