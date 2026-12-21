from __future__ import annotations

import cv2
import numpy as np


def segment_foreground(image: np.ndarray, background: np.ndarray, roi: np.ndarray,
                       config: dict) -> tuple[np.ndarray, dict]:
    """Frozen M0 HSV background difference with optional, explicit morphology."""
    if image.shape != background.shape or image.shape[:2] != roi.shape[:2]:
        raise ValueError("image, background and ROI must share dimensions")
    p = config["segmentation"]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
    bg = cv2.cvtColor(background, cv2.COLOR_BGR2HSV).astype(np.int16)
    delta = np.abs(hsv - bg).astype(np.float32)
    delta[:, :, 0] = np.minimum(delta[:, :, 0], 180.0 - delta[:, :, 0]) * 2.0
    weights = np.asarray(p.get("weights", [0.0, 0.7, 0.3]), np.float32)
    score = np.rint(np.sum(delta * weights, axis=2)).clip(0, 255).astype(np.uint8)
    blur = int(p.get("blur", 3))
    if blur > 1:
        score = cv2.GaussianBlur(score, (blur, blur), 0)
    roi_values = score[roi > 0]
    threshold, _ = cv2.threshold(roi_values.reshape(-1, 1), 0, 255,
                                 cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = np.where(score > threshold, 255, 0).astype(np.uint8)
    mask[roi == 0] = 0
    morph = int(p.get("morphology", 3))
    if morph > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph, morph))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask[roi == 0] = 0
    return mask, {"method": "M0_HSV_background", "otsu_threshold": float(threshold),
                  "morphology_kernel_px": morph, "foreground_pixels": int(cv2.countNonZero(mask)),
                  "roi_pixels": int(cv2.countNonZero(roi))}
