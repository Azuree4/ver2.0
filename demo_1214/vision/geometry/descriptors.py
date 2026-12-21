from __future__ import annotations

import cv2
import numpy as np


def describe(mask: np.ndarray, component: dict, topology: dict) -> dict:
    x, y, w, h = component["bbox_xywh"]
    contours, hierarchy = topology["contours"], topology["hierarchy"]
    oi = topology["outer_index"]
    outer = contours[oi] if oi is not None else None
    area = float(component["area_px"])
    outer_area = abs(float(cv2.contourArea(outer))) if outer is not None else 0.0
    per = float(cv2.arcLength(outer, True)) if outer is not None else 0.0
    rect = cv2.minAreaRect(outer) if outer is not None else ((0., 0.), (0., 0.), 0.)
    rw, rh = rect[1]; aspect = max(rw, rh) / min(rw, rh) if min(rw, rh) > 0 else None
    hull_area = float(cv2.contourArea(cv2.convexHull(outer))) if outer is not None else 0.0
    moments = cv2.moments((mask > 0).astype(np.uint8), binaryImage=True)
    mu20, mu02, mu11 = moments["mu20"]/area, moments["mu02"]/area, moments["mu11"]/area
    eig, eigvec = np.linalg.eigh([[mu20,mu11],[mu11,mu02]])
    axis=eigvec[:,int(np.argmax(eig))]
    axis_angle=float(np.arctan2(axis[1],axis[0]) % np.pi) if eig[-1]-eig[0] > 1e-9 else None
    holes = topology["hole_indices"]
    inner_per = sum(hierarchy[i]["perimeter_px"] for i in holes)
    return {"material_area_px": area, "outer_area_px2": outer_area,
            "hole_count": len(holes), "hole_areas_px2": [hierarchy[i]["area_px2"] for i in holes],
            "outer_perimeter_px": per, "total_inner_perimeter_px": inner_per,
            "bbox_xywh_px": [x,y,w,h], "min_area_rect_px": [list(map(float,rect[0])), list(map(float,rect[1])), float(rect[2])],
            "aspect_ratio": aspect, "extent": area/(w*h) if w*h else None,
            "convex_hull_area_px2": hull_area, "solidity": area/hull_area if hull_area else None,
            "circularity": 4*np.pi*outer_area/(per*per) if per else None,
            "hole_area_ratio": sum(hierarchy[i]["area_px2"] for i in holes)/outer_area if outer_area else None,
            "equivalent_diameter_px": float(np.sqrt(4*area/np.pi)),
            "material_centroid_px": list(component["centroid_px"]),
            "outer_centroid_px": ([float(cv2.moments(outer)["m10"]/cv2.moments(outer)["m00"]),
                                    float(cv2.moments(outer)["m01"]/cv2.moments(outer)["m00"])]
                                   if outer is not None and cv2.moments(outer)["m00"] else None),
            "second_central_moments_px2": [float(mu20),float(mu02),float(mu11)],
            "principal_axis_eigenvalues_px2": eig.tolist(),
                "principal_axis_orientation_rad_undirected": axis_angle,
            "euler_characteristic": topology["euler_characteristic"]}
