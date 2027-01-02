from dataclasses import dataclass, replace
import numpy as np
from shapely.affinity import affine_transform
from shapely import segmentize, transform
from shapely.geometry import MultiPoint, Polygon, LineString


def is_annular(wp):
    return wp.class_name in {"mo_bia", "vanh_khuyen"}


def _arc_map(pose, geometry, wp):
    """Unroll the lettering along the tangent, then wrap it around the hole."""
    origin = np.asarray(wp.origin_xy_mm)
    anchor = pose.world_center(wp) - origin
    radius = np.linalg.norm(anchor)
    theta = np.arctan2(anchor[1], anchor[0])
    center = np.mean(np.array(geometry.bounds).reshape(2, 2), axis=0)

    def bend(points):
        x, y = rotate_xy(points - center, pose.angle).T * pose.scale
        angles = theta - x / max(radius, 1e-6)
        return origin + (radius + y[:, None]) * np.column_stack((np.cos(angles), np.sin(angles)))

    return bend


def _arc_frame(bounds, bend, scale):
    left, bottom, right, top = bounds
    # Each quarter starts at a scale handle.
    vertices = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    steps = int(np.clip(np.ceil(max(right - left, top - bottom) * scale / .25), 2, 2048))
    edges = np.linspace(vertices, np.roll(vertices, -1, axis=0), steps, endpoint=False, axis=1)
    return bend(edges.reshape(-1, 2))


def _band_dimensions(wp, safe):
    measurements = wp.metadata.get("measurements", {})
    inner = measurements.get("d_trong_mm")
    outer = measurements.get("d_ngoai_mm")
    if not inner or not outer:
        hole = safe.inner_contours[0]
        inner = np.sqrt(hole.area * 4 / np.pi)
        outer = min(np.subtract(safe.outer_contour.bounds[2:], safe.outer_contour.bounds[:2]))
    radius = (outer + inner) / 4
    height = (outer - inner) / 2 - 2 * safe.safety_margin_mm
    return radius, height


def fit_annular(geometry, wp, safe, edge="Center", scale=None):
    """Place the frame on the main band, clear of locator holes and cutouts."""
    size = np.subtract(geometry.bounds[2:], geometry.bounds[:2])
    radius, height = _band_dimensions(wp, safe)
    center_angle = 180 if wp.class_name == "vanh_khuyen" else 0
    preferred = {"Center": center_angle, "Top": 90, "Bottom": -90, "Left": 180, "Right": 0}[edge]
    offsets = np.arange(5, 181, 5)
    angles = preferred + np.r_[0, np.column_stack((offsets, -offsets)).ravel()[:-1]]
    if edge == "Center":
        angles = np.array([center_angle])
    anchors = radius * np.column_stack(
        (np.cos(np.radians(angles)), np.sin(np.radians(angles))))
    factor = scale or min(height * .8 / max(size[1], .001),
                          .82 * 2 * np.pi * radius / max(size[0], .001), 1.)
    for _ in range(1 if scale else 30):
        if factor < .001:
            return None
        if factor * size[0] < 2 * np.pi * radius:
            for dx, dy in anchors:
                pose = LocalPlacement(dx, dy, scale=factor)
                frame = _arc_frame(geometry.bounds, _arc_map(pose, geometry, wp), factor)
                if frame_fits(frame, safe):
                    return pose
        factor *= .9
    return None


def rotate_xy(points, degrees):
    radians = np.deg2rad(degrees)
    c, s = np.cos(radians), np.sin(radians)
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


@dataclass(frozen=True)
class LocalPlacement:
    dx: float = 0
    dy: float = 0
    angle: float = 0
    scale: float = 1

    def __post_init__(self):
        if not np.isfinite([self.dx, self.dy, self.angle, self.scale]).all() or self.scale <= 0:
            raise ValueError("Placement needs a positive scale and finite coordinates")

    def world_center(self, wp):
        return np.asarray(wp.origin_xy_mm) + rotate_xy((self.dx, self.dy), wp.angle_deg)

    def project(self, geometry, wp):
        if is_annular(wp):
            bend = _arc_map(self, geometry, wp)
            sampled = segmentize(geometry, max_segment_length=max(.2 / self.scale, geometry.length / 100000))
            return transform(sampled, bend), _arc_frame(geometry.bounds, bend, self.scale)
        left, bottom, right, top = geometry.bounds
        center = np.array([(left + right) / 2, (top + bottom) / 2])
        angle = wp.angle_deg + self.angle
        x_axis, y_axis = rotate_xy(np.eye(2), angle) * self.scale
        offset = self.world_center(wp) - center @ np.array([x_axis, y_axis])
        placed = affine_transform(geometry, (x_axis[0], y_axis[0], x_axis[1], y_axis[1], *offset))
        corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
        corners = rotate_xy(corners - center, angle) * self.scale + self.world_center(wp)
        return placed, corners

    def fits(self, geometry, wp, safe):
        _, corners = self.project(geometry, wp)
        return frame_fits(corners, safe)


def frame_fits(corners, safe):
    if len(corners) > 4:
        outline = corners
        footprint = Polygon(outline)
        if not footprint.is_valid:
            if footprint.area > 1e-9:
                return False
            footprint = LineString(outline)
    else:
        footprint = MultiPoint(corners).convex_hull
    return safe.valid and safe.safe_region.covers(footprint) and not any(
        footprint.intersects(region) for region in safe.forbidden_regions
    )


def fit_template(layers, source, target):
    """Preserve local offsets and angles. Shrink the whole layout together if needed."""
    wp, safe = target
    if wp.class_name != source[0].class_name or not layers or not safe.valid:
        return None
    curved = is_annular(wp)
    if curved:
        radius, height = _band_dimensions(wp, safe)
        old_radius, old_height = _band_dimensions(*source)
        if min(height, old_height) <= 0:
            return None

    def candidate(factor):
        poses = []
        for geometry, pose in layers:
            offset_factor = factor
            if curved:
                # Keep each angular anchor and its relative depth in the band.
                distance = np.hypot(pose.dx, pose.dy)
                if distance <= 0:
                    return None
                offset_factor = (radius + (distance - old_radius) * height / old_height) / distance
            new = replace(pose, dx=pose.dx * offset_factor, dy=pose.dy * offset_factor,
                          scale=pose.scale * factor)
            if new.scale < .001 or not new.fits(geometry, wp, safe):
                return None
            poses.append(new)
        return poses

    # Try full size first. Holes may interrupt the range of valid scales.
    high = 1.
    for factor in np.linspace(1., .01, 51):
        result = candidate(factor)
        if result:
            if factor == 1.:
                return result
            for _ in range(12):
                mid = (factor + high) / 2
                better = candidate(mid)
                if better:
                    result, factor = better, mid
                else:
                    high = mid
            return result
        high = factor
    return None


def align_to_region(pose, geometry, wp, safe, edge):
    """Find the outermost covered frame along the chosen workpiece axis."""
    from dataclasses import replace
    from shapely.affinity import rotate, translate
    from shapely import convex_hull, covers, polygons, prepare

    local = rotate(translate(safe.safe_region, -wp.origin_xy_mm[0], -wp.origin_xy_mm[1]),
                   -wp.angle_deg, origin=(0, 0))
    prepare(local)
    _, corners = pose.project(geometry, wp)
    offsets = rotate_xy(corners - pose.world_center(wp), -wp.angle_deg)
    lo = np.array(local.bounds[:2]) - offsets.min(axis=0)
    hi = np.array(local.bounds[2:]) - offsets.max(axis=0)
    if np.any(lo > hi + 1e-9):
        return None
    axis = 0 if edge in ("Left", "Right") else 1
    other = 1 - axis
    initial = np.array([pose.dx, pose.dy])
    samples = np.unique(np.r_[np.linspace(lo[other], hi[other], 81),
                               np.clip(initial[other], lo[other], hi[other])])
    samples = samples[np.argsort(abs(samples - initial[other]))]
    coords = np.empty((len(samples), 2))
    coords[:, other] = samples

    def candidate(value):
        coords[:, axis] = value
        frames = convex_hull(polygons(coords[:, None, :] + offsets))
        for index in np.flatnonzero(covers(local, frames)):
            result = replace(pose, dx=coords[index, 0], dy=coords[index, 1])
            if result.fits(geometry, wp, safe):
                return result
        return None

    steps = np.linspace(lo[axis], hi[axis], 101)
    if edge in ("Right", "Top"):
        steps = steps[::-1]
    outside = steps[0]
    for value in steps:
        result = candidate(value)
        if result is not None:
            inside = value
            for _ in range(12):
                mid = (outside + inside) / 2
                better = candidate(mid)
                if better is None:
                    outside = mid
                else:
                    inside, result = mid, better
            return result
        outside = value
    return None
