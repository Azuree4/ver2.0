"""Bidirectional scans in machine millimetres, clipped to the fitted artwork."""
from collections import defaultdict
from math import ceil

import numpy as np
from shapely import get_coordinates, make_valid
from shapely.geometry import Polygon


def _polygons(geometry):
    if isinstance(geometry, Polygon) and not geometry.is_empty:
        yield geometry
    elif hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from _polygons(child)


def _crossings(polygon, ys):
    """Pair intersections of a scan row with exterior and interior ring edges."""
    vertices, rings = get_coordinates([polygon.exterior, *polygon.interiors], return_index=True)
    # Ignore horizontal edges and the artificial links between successive rings.
    use = (rings[:-1] == rings[1:]) & (vertices[:-1, 1] != vertices[1:, 1])
    x0, y0 = vertices[:-1][use].T
    x1, y1 = vertices[1:][use].T
    low, high = np.minimum(y0, y1), np.maximum(y0, y1)
    for y in ys:
        # Half-open endpoints count a shared vertex only once at a crossing.
        active = (low <= y) & (y < high)
        t = (y - y0[active]) / (y1[active] - y0[active])
        xs = np.sort(x0[active] + t * (x1[active] - x0[active]))
        for start, end in xs.reshape(-1, 2):
            if start < end:
                yield float(y), (float(start), float(end))


def scan_paths(geometry, interval):
    """Return laser-on spans only. Gaps between spans are traveled laser-off."""
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    _, bottom, _, top = geometry.bounds
    count = max(1, ceil((top - bottom) / interval))
    pitch = (top - bottom) / count
    rows = bottom + (np.arange(count) + .5) * pitch
    spans = defaultdict(list)
    for polygon in _polygons(geometry):
        _, low, _, high = polygon.bounds
        ys = rows[np.searchsorted(rows, low, side="right"):np.searchsorted(rows, high)]
        # A dot or accent narrower than one row still needs an engraving pass.
        if not len(ys):
            ys = [(low + high) / 2]
        for y, span in _crossings(polygon, ys):
            spans[y].append(span)
    for i, y in enumerate(sorted(spans)):
        reverse = bool(i % 2)
        for left, right in sorted(spans[y], reverse=reverse):
            if reverse:
                yield [(right, y), (left, y)]
            else:
                yield [(left, y), (right, y)]
