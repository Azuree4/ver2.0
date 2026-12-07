from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "segment" / "yolo11n_custom" / "weights" / "best.pt"
LEGACY_SCRIPT = PROJECT_ROOT / "12_03.py"


@lru_cache(maxsize=1)
def load_legacy_pipeline() -> ModuleType:
    """Load the unchanged 12_03.py module by path (its filename is not an identifier)."""
    if not LEGACY_SCRIPT.is_file():
        raise FileNotFoundError(f"Không tìm thấy pipeline nhận diện gốc: {LEGACY_SCRIPT}")
    spec = importlib.util.spec_from_file_location("legacy_12_03", LEGACY_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Không thể nạp pipeline nhận diện: {LEGACY_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class YoloSegDetector:
    """Thin wrapper around 12_03.infer_detections; no detection logic is copied."""

    def __init__(self, weights_path: str | Path | None = None, model=None) -> None:
        self.legacy = load_legacy_pipeline()
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
        if model is not None:
            self.model = model
            return
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy YOLO weights: {self.weights_path}")
        from ultralytics import YOLO

        self.model = YOLO(str(self.weights_path), task="segment")

    def detect(self, image: np.ndarray) -> list[dict]:
        if image is None or image.size == 0:
            raise ValueError("Ảnh đầu vào rỗng.")
        return self.legacy.infer_detections(image, self.model)
