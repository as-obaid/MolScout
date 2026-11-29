"""Replaceable recognizer adapters. Model inference runs only when selected."""
from __future__ import annotations
from pathlib import Path
import json
import subprocess
import sys
from typing import Protocol


class Recognizer(Protocol):
    name: str
    def predict(self, image_path: Path) -> str: ...


class DECIMERRecognizer:
    name = "decimer"
    def __init__(self) -> None:
        try:
            from DECIMER import predict_SMILES
        except ImportError as exc:
            raise RuntimeError("Install DECIMER in a compatible environment") from exc
        self._predict = predict_SMILES

    def predict(self, image_path: Path) -> str:
        output = self._predict(str(image_path))
        if isinstance(output, (tuple, list)):
            output = output[0] if output else ""
        return str(output or "")


class MolScribeRecognizer:
    name = "molscribe"
    def __init__(self, checkpoint: Path, device: str | None = None) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MolScribe checkpoint not found: {checkpoint}")
        try:
            import torch
            from molscribe import MolScribe
        except ImportError as exc:
            raise RuntimeError("Install MolScribe, PyTorch and compatible dependencies") from exc
        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = MolScribe(str(checkpoint), device=torch.device(selected_device))

    def predict(self, image_path: Path) -> str:
        result = self._model.predict_image_file(str(image_path))
        if not isinstance(result, dict):
            raise TypeError("Unexpected MolScribe response; expected dictionary")
        return str(result.get("smiles") or "")


class ExternalBridgeRecognizer:
    """Integrate MolGlyph or another team reader via a trusted Python bridge.

    Bridge contract: python bridge.py <image-file> prints JSON {"smiles":"..."}.
    Avoids assuming undocumented MolGlyph/BioMiner import interfaces.
    """
    def __init__(self, name: str, bridge_path: Path, timeout_seconds: int = 120) -> None:
        self.name = name
        self.bridge_path = bridge_path.resolve()
        self.timeout_seconds = timeout_seconds
        if not self.bridge_path.is_file():
            raise FileNotFoundError(f"Bridge script not found: {self.bridge_path}")

    def predict(self, image_path: Path) -> str:
        completed = subprocess.run(
            [sys.executable, str(self.bridge_path), str(image_path.resolve())],
            text=True, capture_output=True, timeout=self.timeout_seconds, check=True
        )
        payload = json.loads(completed.stdout.strip())
        if not isinstance(payload, dict) or not isinstance(payload.get("smiles"), str):
            raise ValueError("Bridge stdout must be JSON containing string key 'smiles'")
        return payload["smiles"]
