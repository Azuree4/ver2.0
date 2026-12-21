from __future__ import annotations

import cv2
import numpy as np


def contour_topology(mask_local: np.ndarray) -> dict:
    """RETR_TREE retains nested boundary relations. Original pixel mask remains authoritative."""
    contours, hierarchy = cv2.findContours((mask_local > 0).astype(np.uint8),
                                            cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {"contours": [], "hierarchy": [], "outer_index": None, "hole_indices": [],
                "reconstruction_iou": 1.0, "reconstruction_changed_pixels": 0,
                "euler_characteristic": 0, "valid": True}
    h = hierarchy[0]
    depths = []
    for i in range(len(contours)):
        d, parent = 0, int(h[i, 3])
        seen = set()
        while parent >= 0 and parent not in seen:
            seen.add(parent); d += 1; parent = int(h[parent, 3])
        depths.append(d)
    roots = [i for i, d in enumerate(depths) if d == 0]
    outer = max(roots, key=lambda i: cv2.contourArea(contours[i])) if roots else None
    holes = [i for i, d in enumerate(depths) if d % 2 == 1]
    # Parity fill: material at even depths, holes at odd depths; draw all boundaries
    # in descending depth so nested independent material islands are restored.
    reconstructed = np.zeros(mask_local.shape, np.uint8)
    for i in sorted(range(len(contours)), key=lambda j: depths[j]):
        cv2.drawContours(reconstructed, contours, i, 255 if depths[i] % 2 == 0 else 0, cv2.FILLED)
    source = (mask_local > 0)
    rec = reconstructed > 0
    union = int(np.count_nonzero(source | rec))
    iou = float(np.count_nonzero(source & rec) / union) if union else 1.0
    rows = [{"index": i, "parent": int(h[i, 3]), "first_child": int(h[i, 2]),
             "next_sibling": int(h[i, 0]), "previous_sibling": int(h[i, 1]),
             "depth": depths[i], "is_hole": bool(depths[i] % 2),
             "area_px2": abs(float(cv2.contourArea(contours[i]))),
             "perimeter_px": float(cv2.arcLength(contours[i], True)),
             "signed_area_px2": float(cv2.contourArea(contours[i], oriented=True)),
             "closed": bool(len(contours[i]) >= 3)} for i in range(len(contours))]
    return {"contours": contours, "hierarchy": rows, "outer_index": outer,
            "hole_indices": holes, "depths": depths, "reconstruction_iou": iou,
            "reconstruction_changed_pixels": int(np.count_nonzero(source != rec)),
            "euler_characteristic": sum(1 if d % 2 == 0 else -1 for d in depths),
            "valid": all(row["closed"] for row in rows)}
