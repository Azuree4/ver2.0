from __future__ import annotations

import cv2
import numpy as np


def connected_components(mask: np.ndarray, connectivity: int = 8, min_area_px: int = 1) -> list[dict]:
    """Return every connected material component; 8-connected foreground is paired with 4-connected background."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=connectivity)
    out = []
    h, w = mask.shape[:2]
    for label in range(1, n):
        x, y, bw, bh, area = map(int, stats[label])
        if area < min_area_px:
            continue
        local = (labels[y:y+bh, x:x+bw] == label).astype(np.uint8) * 255
        out.append({"label": label, "area_px": area, "bbox_xywh": (x, y, bw, bh),
                    "offset_xy": (x, y), "mask_local": local,
                    "centroid_px": tuple(map(float, centroids[label])),
                    "touches_image_border": x == 0 or y == 0 or x+bw == w or y+bh == h})
    return out
