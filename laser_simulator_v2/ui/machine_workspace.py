from __future__ import annotations
import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

class MachineWorkspace:
    def __init__(self, width_mm=300.0, height_mm=300.0, pixels=900):
        self.width_mm, self.height_mm, self.pixels = width_mm, height_mm, pixels
    def to_canvas(self, points):
        scale = self.pixels / max(self.width_mm, self.height_mm)
        return np.asarray(points) * [scale, -scale] + [60, 60 + self.height_mm * scale]

    def from_canvas(self, points):
        scale = self.pixels / max(self.width_mm, self.height_mm)
        return (np.asarray(points) - [60, 60 + self.height_mm * scale]) / [scale, -scale]

    def render(self, safe_regions=(), fits=(), simulation=None, *, show_safe_regions=True):
        p, w, h = self.pixels, self.width_mm, self.height_mm
        margin = 60
        canvas = np.full((p + margin * 2, p + margin * 2, 3), 247, np.uint8)
        scale = p / max(w, h)
        def pt(xy): return (margin + round(xy[0] * scale), margin + round((h - xy[1]) * scale))
        bed_tl, bed_br = pt((0, h)), pt((w, 0))
        cv2.rectangle(canvas, bed_tl, bed_br, (40, 40, 40), 2)
        for x in np.arange(0, w + .01, 10):
            a, b = pt((x, 0)), pt((x, h)); cv2.line(canvas, a, b, (225, 225, 225), 1)
            cv2.putText(canvas, f"{x:g}", (a[0]-10, bed_br[1]+18), cv2.FONT_HERSHEY_SIMPLEX, .35, (80,80,80), 1)
        for y in np.arange(0, h + .01, 10):
            a, b = pt((0, y)), pt((w, y)); cv2.line(canvas, a, b, (225, 225, 225), 1)
            cv2.putText(canvas, f"{y:g}", (margin-32, a[1]+4), cv2.FONT_HERSHEY_SIMPLEX, .35, (80,80,80), 1)
        cv2.putText(canvas, "Machine coordinates (mm), origin bottom-left", (margin, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (30,30,30), 1)
        for safe in safe_regions:
            for polygon in _polys(safe.outer_contour):
                pts = np.array([pt(c) for c in polygon.exterior.coords], np.int32)
                cv2.polylines(canvas,[pts],True,(40,120,200),2,cv2.LINE_AA)
            for inner in safe.inner_contours:
                for polygon in _polys(inner):
                    pts=np.array([pt(c) for c in polygon.exterior.coords],np.int32)
                    cv2.polylines(canvas,[pts],True,(0,80,220),2,cv2.LINE_AA)
            if show_safe_regions and safe.valid:
                for polygon in _polys(safe.safe_region):
                    pts = np.array([pt(c) for c in polygon.exterior.coords], np.int32)
                    rings = [pts]
                    rings.extend(np.array([pt(c) for c in ring.coords], np.int32) for ring in polygon.interiors)
                    layer=canvas.copy(); cv2.fillPoly(layer,rings,(195,245,195)); canvas[:]=cv2.addWeighted(layer,.35,canvas,.65,0)
                    cv2.polylines(canvas,[pts],True,(20,160,30),2,cv2.LINE_AA)
                    for ring in rings[1:]: cv2.polylines(canvas,[ring],True,(0,80,220),2,cv2.LINE_AA)
            for forbidden in safe.forbidden_regions:
                for polygon in _polys(forbidden):
                    pts=np.array([pt(c) for c in polygon.exterior.coords],np.int32); cv2.fillPoly(canvas,[pts],(100,100,245)); cv2.polylines(canvas,[pts],True,(0,0,220),2)
        for fit in fits:
            if not fit.success or fit.geometry_mm is None: continue
            for line in _lines(fit.geometry_mm):
                pts=np.array([pt(c) for c in line.coords],np.int32); cv2.polylines(canvas,[pts],False,(210,80,25),2)
        if simulation and simulation.valid:
            labels = {}
            for step in simulation.steps:
                pts = np.rint(self.to_canvas(step.path_xy_mm)).astype(np.int32)
                if step.laser_expected_on:
                    cv2.polylines(canvas, [pts], False, (55, 45, 205), 2, cv2.LINE_AA)
                    labels.setdefault(step.workpiece_id, pts[0])
                else:
                    start, end = pts
                    length = max(1., np.linalg.norm(end - start))
                    direction = (end - start) / length
                    for offset in np.arange(0, length, 10):
                        a, b = (tuple(np.rint(start + direction * v).astype(int))
                                for v in (offset, min(offset + 6, length)))
                        cv2.line(canvas, a, b, (174, 102, 18), 1, cv2.LINE_AA)
            for number, key in enumerate(simulation.workpiece_order, 1):
                cv2.putText(canvas, str(number), tuple(labels[key] - [0, 10]),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (50, 50, 50), 2, cv2.LINE_AA)
            cv2.circle(canvas, tuple(pts[-1]), 5, (174, 102, 18), -1, cv2.LINE_AA)
        cv2.putText(canvas,"Safe region (green)   |   Forbidden area (red)",(margin, p+margin+35),cv2.FONT_HERSHEY_SIMPLEX,.45,(50,50,50),1)
        return canvas

def _polys(g):
    if isinstance(g, Polygon): return [g]
    if hasattr(g,"geoms"): return [p for x in g.geoms for p in _polys(x)]
    return []
def _lines(g):
    if g.geom_type == "LineString": return [g]
    if isinstance(g, Polygon): return [g.exterior,*g.interiors]
    if hasattr(g,"geoms"): return [line for x in g.geoms for line in _lines(x)]
    return []

