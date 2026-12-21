"""CAD-reference pose fitting and provisional evaluation for the engraving vision project.

CAD fitting uses original-image edges in YOLO-bounded search ROIs, never YOLO contours
as fitting targets. Reported CAD deviations are provisional and are not physical ground truth.
"""
from __future__ import annotations

import csv
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from ezdxf import path as ezpath
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "Test_Images_Adr"
WEIGHTS = ROOT / "runs" / "segment" / "yolo11n_custom" / "weights" / "best.pt"
CAD_DIR = ROOT / "mapping"
VISION_CSV = ROOT / "Consult_cr_2" / "coordinate_frames.csv"
OUT = ROOT / "consult_ssdemo"
OVERLAYS, RESULTS, REPORTS, DEBUG = (OUT / n for n in ("outputs/overlays", "outputs/results", "outputs/reports", "outputs/debug"))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_NAMES = {0: "hinh_chu_nhat", 1: "mo_bia", 2: "vanh_khuyen"}
CAD_FILES = {"mo_bia": CAD_DIR / "mo_bia.dxf", "vanh_khuyen": CAD_DIR / "vanh_khuyen.dxf"}
# Provisional image-edge fitting settings; calibrate/validate with real data before use.
CANNY_LOW, CANNY_HIGH = 45, 130
SAMPLE_TOL_MM = 0.20
FIT_INLIER_PX = 3.0
SCALE_MIN_FACTOR, SCALE_MAX_FACTOR = 0.70, 1.35
ANGLE_START_STEP_DEG = 30
MAX_FIT_POINTS = 1000
COLORS = {"A": (255, 100, 0), "B": (0, 220, 255), "cad": (40, 255, 40)}


def image_to_math(point, height):
    """OpenCV pixel-center (u,v) -> bottom-left pixel-center (X,Y), no off-by-one."""
    return np.array([float(point[0]), float(height - 1 - point[1])], dtype=float)


def math_to_image(point, height):
    point = np.asarray(point, dtype=float)
    converted = point.copy()
    converted[..., 1] = height - 1 - point[..., 1]
    return converted


def wrap_deg(angle):
    return (float(angle) + 180.0) % 360.0 - 180.0


def sample_entity(entity, tolerance=SAMPLE_TOL_MM):
    """Flatten supported DXF geometry, including bulges via ezdxf path conversion."""
    if entity.dxftype() not in {"LINE", "CIRCLE", "ARC", "LWPOLYLINE", "POLYLINE", "SPLINE"}:
        return None
    try:
        path = ezpath.make_path(entity)
        pts = np.asarray([(v.x, v.y) for v in path.flattening(distance=tolerance, segments=8)], dtype=float)
        return pts if len(pts) >= 2 else None
    except Exception as exc:
        warnings.warn(f"Could not sample {entity.dxftype()}: {exc}")
        return None


def load_cad(class_name):
    path = CAD_FILES.get(class_name)
    if path is None or not path.is_file():
        return None, f"Missing CAD file for class {class_name}: {path or CAD_DIR / (class_name + '.dxf')}"
    try:
        doc = ezdxf.readfile(path)
    except Exception as exc:
        return None, f"Cannot read DXF: {exc}"
    unit_code = int(doc.header.get("$INSUNITS", 0) or 0)
    if unit_code != 4:
        return None, f"DXF units are not verified as millimeters ($INSUNITS={unit_code}); refusing physical CAD scale"
    pieces, unsupported = [], []
    for entity in doc.modelspace():
        typ = entity.dxftype()
        if typ in {"DIMENSION", "POINT", "TEXT", "MTEXT", "INSERT", "HATCH", "LEADER"}:
            continue
        pts = sample_entity(entity)
        if pts is not None:
            pieces.append((typ, entity, pts))
        elif typ not in {"VIEWPORT"}:
            unsupported.append(typ)
    if not pieces:
        return None, "No supported geometric boundaries found in DXF"
    # Machining origins are identified from actual circle geometry, not fixed CAD coordinates.
    circles = [(np.array(tuple(e.dxf.center)[:2], float), float(e.dxf.radius))
               for typ, e, _ in pieces if typ == "CIRCLE"]
    cad_warnings = []
    if class_name == "vanh_khuyen":
        groups = []
        for center, radius in circles:
            if not any(np.linalg.norm(center - c) < 1e-3 for c, _ in groups):
                groups.append((center, radius))
        # Count concentric circles from the original entity list at each unique center.
        candidates = [(c, r) for c, r in groups
                      if sum(np.linalg.norm(c2-c) < 1e-3 for c2, _ in circles) >= 2]
        if not candidates:
            return None, "Cannot identify intended concentric inner circle from DXF circles"
        origin = min(candidates, key=lambda pair: pair[1])[0]
        feature = next(((c, r) for c, r in circles if r < 2.0 and np.linalg.norm(c-origin) > 2.0), None)
        if feature is None:
            return None, "Ring DXF has no separate small reference feature; orientation is undefined"
        # Vision convention: x is the clockwise perpendicular to center->locator-hole.
        feature_vector = feature[0] - origin
        axis_offset_deg = math.degrees(math.atan2(-feature_vector[0], feature_vector[1]))
    elif class_name == "mo_bia":
        small = [(c, r) for c, r in circles if 0.5 <= r <= 1.5]
        if len(small) != 1:
            return None, f"Expected one phi-2 mm reference circle in mo_bia DXF; found {len(small)}"
        origin = small[0][0]
        feature = small[0]
        # Directed opener axis is defined from the reference hole toward the main opening.
        main_circle = next(((c, r) for c, r in circles if r >= 15.0), None)
        if main_circle is None:
            return None, "Cannot find the main circular feature to define opener direction"
        v = main_circle[0] - origin
        axis_offset_deg = math.degrees(math.atan2(v[1], v[0]))
    else:
        # No rectangle DXF currently exists in mapping; a center/origin cannot be assumed.
        return None, "Rectangle CAD reference unavailable; mapping/hinh_chu_nhat.dxf is missing"
    # The supplied drawings contain explicit centerlines/crosshairs as LINE entities,
    # plus a middle-radius construction circle on the ring. They are not material edges.
    filtered = []
    ring_radii = [r for c, r in circles if r > 10 and np.linalg.norm(c-origin) < 1e-3]
    ring_inner, ring_outer = (min(ring_radii), max(ring_radii)) if ring_radii else (None, None)
    for typ, entity, pts in pieces:
        if typ == "LINE":
            line_length = float(np.linalg.norm(pts[-1] - pts[0]))
            midpoint = (pts[0] + pts[-1]) / 2
            if class_name == "vanh_khuyen":
                cad_warnings.append("Excluded DXF construction centerlines")
                continue
            if line_length > 20 or (line_length < 8 and np.linalg.norm(midpoint-origin) < 5):
                cad_warnings.append("Excluded DXF construction centerline/crosshair")
                continue
        if (class_name == "vanh_khuyen" and typ == "CIRCLE" and
                ring_inner is not None and ring_inner + 1e-3 < float(entity.dxf.radius) < ring_outer - 1e-3):
            cad_warnings.append("Excluded DXF middle-radius construction circle")
            continue
        filtered.append((typ, entity, pts))
    pieces = filtered
    if not pieces:
        return None, "All DXF entities were classified as construction geometry"
    all_points = np.concatenate([p for _, _, p in pieces])
    centered = all_points - origin
    # Uniform arc-length resampling of each entity prevents dense curves dominating loss.
    sampled = []
    for _, _, pts in pieces:
        pts = pts - origin
        delta = np.diff(pts, axis=0)
        lengths = np.r_[0.0, np.cumsum(np.linalg.norm(delta, axis=1))]
        if lengths[-1] <= 1e-8:
            continue
        count = max(2, int(math.ceil(lengths[-1] / max(SAMPLE_TOL_MM, 0.08))) + 1)
        target = np.linspace(0, lengths[-1], min(count, 3000))
        sampled.append(np.column_stack([np.interp(target, lengths, pts[:, k]) for k in range(2)]))
    points = np.concatenate(sampled) if sampled else centered
    if len(points) > MAX_FIT_POINTS:
        points = points[np.linspace(0, len(points)-1, MAX_FIT_POINTS).astype(int)]
    segments = [s for s in sampled]
    return {"points": points, "segments": segments, "all_points": centered, "origin_dxf": origin.tolist(),
            "reported_axis_offset_deg": axis_offset_deg,
            "class": class_name, "units": "mm", "warnings": sorted(set(unsupported + cad_warnings))}, None


def read_vision_poses():
    poses = {}
    if not VISION_CSV.is_file():
        return poses
    with VISION_CSV.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "OK" and row.get("origin_x_px") and row.get("origin_y_px"):
                poses[(row["image"], row["class"])] = {
                    "x_px": float(row["origin_x_px"]), "y_px": float(row["origin_y_px"]),
                    "theta_deg": float(row["x_axis_angle_deg"]),
                    "origin_definition": "Existing Consult_cr_2 vision output; see method field",
                    "method": row.get("method", "Consult_cr_2")}
    return poses


def sample_mask(raw_mask, shape):
    h, w = shape[:2]
    mask = (raw_mask > 0.5).astype(np.uint8) * 255
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def build_edge_distance(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    pad = max(15, int(max(x2-x1, y2-y1) * 0.18))
    x1, y1, x2, y2 = max(0, x1-pad), max(0, y1-pad), min(w, x2+pad), min(h, y2+pad)
    if x2-x1 < 8 or y2-y1 < 8:
        return None
    roi = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH, L2gradient=True)
    # A distance transform gives each image point its distance to the nearest original-image edge.
    dist = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
    return {"distance": dist, "edges": edges, "offset": (x1, y1), "shape": image.shape[:2]}


def cad_to_image(cad_pts, tx, ty, theta, scale, height):
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    math_pts = scale * (cad_pts @ rot.T) + np.array([tx, ty])
    return math_to_image(math_pts, height)


def fit_cad(cad, image, bbox):
    fields = build_edge_distance(image, bbox)
    if fields is None:
        return None, "FIT_FAILED", "Invalid or too-small image ROI"
    dist, edges = fields["distance"], fields["edges"]
    ox, oy = fields["offset"]
    h = image.shape[0]
    x1, y1, x2, y2 = [float(x) for x in bbox]
    bw, bh = max(1.0, x2-x1), max(1.0, y2-y1)
    cad_pts = cad["points"]
    cad_span = np.ptp(cad_pts, axis=0)
    base_scale = min(bw / max(cad_span[0], 1e-6), bh / max(cad_span[1], 1e-6))
    base_scale = float(np.clip(base_scale, 0.2, 100.0))
    mask_center = np.array([(x1+x2)/2, (y1+y2)/2])
    tx0, ty0 = image_to_math(mask_center, h)
    # Bounded similarity transform; bbox is only the search-region initializer.
    lo_scale, hi_scale = base_scale*SCALE_MIN_FACTOR, base_scale*SCALE_MAX_FACTOR
    if len(cad_pts) > 500:
        cad_pts = cad_pts[np.linspace(0, len(cad_pts)-1, 500).astype(int)]
    def residual(q):
        tx, ty, theta, scale = q
        xy = cad_to_image(cad_pts, tx, ty, theta, scale, h)
        col, row = xy[:, 0]-ox, xy[:, 1]-oy
        vals = map_coordinates(dist, np.vstack([row, col]), order=1, mode="constant", cval=30.0)
        return vals
    best = None
    for deg in range(-180, 180, ANGLE_START_STEP_DEG):
        q0 = np.array([tx0, ty0, math.radians(deg), base_scale])
        lower = [tx0-bw*.25, ty0-bh*.25, -10*math.pi, lo_scale]
        upper = [tx0+bw*.25, ty0+bh*.25, 10*math.pi, hi_scale]
        try:
            fit = least_squares(residual, q0, bounds=(lower, upper), loss="soft_l1", f_scale=2.0,
                                max_nfev=100, diff_step=1e-3, x_scale=[max(5,bw*.1), max(5,bh*.1), .2, max(.1,base_scale*.1)])
        except (ValueError, FloatingPointError):
            continue
        values = residual(fit.x)
        objective = float(np.mean(np.minimum(values, 12.0)))
        if best is None or objective < best[0]:
            best = (objective, fit, values)
    if best is None:
        return None, "FIT_FAILED", "All multistart optimizer runs failed"
    objective, fit, values = best
    tx, ty, theta, scale = map(float, fit.x)
    coverage = float(np.mean(values <= FIT_INLIER_PX))
    median = float(np.median(values))
    p95 = float(np.percentile(values, 95))
    if cad["class"] == "mo_bia":
        # Asymmetric outline must fit across most of its sampled boundary, including tails.
        status = "OK" if fit.success and coverage >= .70 and median <= 4.0 and p95 <= 8.0 else "REJECTED"
    else:
        # Concentric ring center remains useful even when its rotation feature is not observable.
        status = "OK" if fit.success and coverage >= .65 and median <= 4.0 else "REJECTED"
    result = {"x_px": tx, "y_px": ty, "theta_deg": wrap_deg(math.degrees(theta)),
              "scale_px_per_mm": scale, "objective_mean_chamfer_px": objective,
              "boundary_coverage_within_3px": coverage, "median_boundary_distance_px": median,
              "p95_boundary_distance_px": p95, "optimizer_success": bool(fit.success),
              "origin_definition": "CAD-defined class machining origin", "units": "pixel / degree"}
    result["fit_theta_deg"] = result["theta_deg"]
    result["theta_deg"] = wrap_deg(result["theta_deg"] + cad["reported_axis_offset_deg"])
    return result, status, "" if status == "OK" else "CAD fit quality is below provisional acceptance thresholds"


def draw_pose(image, pose, key, color, text):
    h = image.shape[0]
    xy = math_to_image([pose["x_px"], pose["y_px"]], h)
    p = tuple(np.rint(xy).astype(int))
    cv2.drawMarker(image, p, color, cv2.MARKER_CROSS, 24, 3, cv2.LINE_AA)
    if pose.get("theta_deg") is not None:
        theta = math.radians(pose["theta_deg"])
        end = (int(round(xy[0]+70*math.cos(theta))), int(round(xy[1]-70*math.sin(theta))))
        cv2.arrowedLine(image, p, end, color, 2, cv2.LINE_AA, tipLength=.2)
    cv2.putText(image, text, (p[0]+8, p[1]+20), cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1, cv2.LINE_AA)


def main():
    for folder in (OVERLAYS, RESULTS, REPORTS, DEBUG):
        folder.mkdir(parents=True, exist_ok=True)
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {WEIGHTS}")
    image_paths = sorted(p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {IMAGE_DIR}")
    model = YOLO(str(WEIGHTS), task="segment")
    vision = read_vision_poses()
    cad_cache = {}
    records = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            records.append({"image": image_path.name, "object_id": None, "class": None,
                            "fit_status": "FIT_FAILED", "pose_status": "BI_CHE_KHUAT", "warnings": ["Unreadable image"]})
            continue
        h, w = image.shape[:2]
        result = model.predict(source=image, imgsz=640, conf=.25, retina_masks=True, verbose=False)[0]
        overlay = image.copy()
        image_records = []
        if result.boxes is None:
            cv2.imwrite(str(OVERLAYS / image_path.name), overlay)
            (RESULTS / f"{image_path.stem}.json").write_text(json.dumps({"image": image_path.name, "objects": []}, indent=2), encoding="utf-8")
            continue
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        masks = None if result.masks is None else result.masks.data.cpu().numpy()
        id_count = defaultdict(int)
        for i, (bbox, class_id, conf) in enumerate(zip(boxes, classes, confs)):
            name = CLASS_NAMES.get(int(class_id), result.names.get(int(class_id), str(class_id)))
            id_count[name] += 1
            obj_id = f"{name}_{id_count[name]}"
            warnings_list = []
            if masks is not None:
                mask = sample_mask(masks[i], image.shape)
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    cv2.drawContours(overlay, cnts, -1, (255, 210, 0), 2, cv2.LINE_AA)
            if name not in cad_cache:
                cad_cache[name] = load_cad(name)
            cad, cad_error = cad_cache[name]
            if cad is None:
                rec = {"image": image_path.name, "object_id": obj_id, "class": name, "confidence": float(conf),
                       "pose_A_vision": vision.get((image_path.name, name)), "pose_B_cad_reference": None,
                       "deviations": None, "fit_status": "FIT_FAILED", "pose_status": "FIT_FAILED",
                       "calibration_status": "CALIBRATION_MISSING", "warnings": [cad_error]}
                image_records.append(rec); records.append(rec); continue
            pose_b, fit_status, fit_note = fit_cad(cad, image, bbox)
            diagnostic = build_edge_distance(image, bbox)
            if diagnostic is not None:
                tag = f"{image_path.stem}_{obj_id}"
                cv2.imwrite(str(DEBUG / f"{tag}_roi_edges.png"), diagnostic["edges"])
                dist_view = np.clip(diagnostic["distance"] * 5, 0, 255).astype(np.uint8)
                cv2.imwrite(str(DEBUG / f"{tag}_distance_transform.png"), dist_view)
            if name == "vanh_khuyen" and pose_b is not None:
                # Circular boundaries locate the center but do not validate rotation;
                # withhold angle until the phi-2 feature is independently verified.
                pose_b["theta_deg"] = None
                warnings_list.append("CAD fit locates the ring center; angle withheld because the phi-2 reference feature was not independently validated against image edges")
            if fit_note:
                warnings_list.append(fit_note)
            if cad["warnings"]:
                warnings_list.append("Unsupported DXF entity types skipped: " + ", ".join(cad["warnings"]))
            pose_a = vision.get((image_path.name, name))
            deviations = None
            # Existing mo_bia Vision origin is the central opening, CAD origin is the phi-2 reference hole.
            # Those origins differ, so comparison is withheld rather than emitting a false center error.
            same_origin = not (name == "mo_bia" and pose_a is not None)
            if pose_a and pose_b and fit_status == "OK" and same_origin:
                dx, dy = pose_a["x_px"]-pose_b["x_px"], pose_a["y_px"]-pose_b["y_px"]
                da = None if name == "vanh_khuyen" else abs(wrap_deg(pose_a["theta_deg"]-pose_b["theta_deg"]))
                if name == "hinh_chu_nhat" and da is not None:
                    da = min(da, abs(180-da))
                deviations = {"delta_X_px": dx, "delta_Y_px": dy, "center_deviation_px": math.hypot(dx,dy),
                              "angle_deviation_deg": da,
                              "reference_label": "CAD reference deviation; not physical ground truth"}
                pose_status = "ANGLE_UNDEFINED" if name == "vanh_khuyen" else "POSE_OK"
            elif name == "vanh_khuyen" and pose_b and fit_status == "OK":
                pose_status = "ANGLE_UNDEFINED"
                warnings_list.append("No comparable Vision pose row found")
            elif name == "mo_bia" and pose_b and fit_status == "OK":
                pose_status = "BI_CHE_KHUAT"
                warnings_list.append("Pose A origin is inner-opening center; Pose B origin is the DXF phi-2 reference hole. Center/angle comparison withheld because origins differ.")
            else:
                pose_status = "BI_CHE_KHUAT" if fit_status == "OK" else "FIT_FAILED"
                if not pose_a:
                    warnings_list.append("No matching successful Vision pose in Consult_cr_2/coordinate_frames.csv")
            rec = {"image": image_path.name, "object_id": obj_id, "class": name, "confidence": float(conf),
                   "pose_A_vision": pose_a, "pose_B_cad_reference": pose_b, "deviations": deviations,
                   "fit_status": fit_status, "pose_status": pose_status,
                   "calibration_status": "CALIBRATION_MISSING", "warnings": warnings_list}
            if pose_a:
                draw_pose(overlay, pose_a, "A", COLORS["A"], f"A {pose_a['x_px']:.1f},{pose_a['y_px']:.1f}px")
            if pose_b and fit_status == "OK":
                draw_pose(overlay, pose_b, "B", COLORS["B"], f"B {pose_b['x_px']:.1f},{pose_b['y_px']:.1f}px")
                # Draw CAD boundary after fitting for visual inspection.
                for segment in cad["segments"]:
                    pts = cad_to_image(segment, pose_b["x_px"], pose_b["y_px"], math.radians(pose_b["fit_theta_deg"]), pose_b["scale_px_per_mm"], h)
                    pts = np.rint(pts).astype(np.int32).reshape(-1,1,2)
                    cv2.polylines(overlay, [pts], False, COLORS["cad"], 1, cv2.LINE_AA)
            if deviations is not None and fit_status == "OK":
                axy = math_to_image([pose_a["x_px"], pose_a["y_px"]], h)
                bxy = math_to_image([pose_b["x_px"], pose_b["y_px"]], h)
                cv2.line(overlay, tuple(np.rint(axy).astype(int)), tuple(np.rint(bxy).astype(int)), (255,255,255), 2, cv2.LINE_AA)
                info = f"dX={deviations['delta_X_px']:.1f} dY={deviations['delta_Y_px']:.1f} e={deviations['center_deviation_px']:.1f}px"
                if deviations.get("angle_deviation_deg") is not None:
                    info += f" da={deviations['angle_deviation_deg']:.1f}deg"
                info += f" fit={pose_b['boundary_coverage_within_3px']:.0%}/{pose_b['median_boundary_distance_px']:.1f}px"
                pos = (int(bbox[0]), min(h-8, int(bbox[3])+20))
                cv2.putText(overlay, info, pos, cv2.FONT_HERSHEY_SIMPLEX, .46, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(overlay, info, pos, cv2.FONT_HERSHEY_SIMPLEX, .46, (255,255,255), 1, cv2.LINE_AA)
            title = f"{obj_id} CAD:{fit_status}/{pose_status}"
            cv2.putText(overlay, title, (int(bbox[0]), max(20, int(bbox[1])-8)), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2, cv2.LINE_AA)
            image_records.append(rec); records.append(rec)
        cv2.imwrite(str(OVERLAYS / image_path.name), overlay)
        (RESULTS / f"{image_path.stem}.json").write_text(json.dumps({"image": image_path.name, "coordinate_convention": "pixel centers; origin bottom-left; X right, Y up; CCW positive", "objects": image_records}, indent=2, ensure_ascii=False), encoding="utf-8")
        edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), CANNY_LOW, CANNY_HIGH)
        cv2.imwrite(str(DEBUG / f"{image_path.stem}_edges.png"), edges)
        print(f"{image_path.name}: {len(image_records)} object(s)")
        for r in image_records:
            p = r.get("pose_B_cad_reference") or {}
            theta = p.get("theta_deg")
            theta_text = "undefined" if theta is None else f"{theta:.1f}"
            bx, by = p.get("x_px"), p.get("y_px")
            pos_text = "unavailable" if bx is None or by is None else f"({bx:.1f},{by:.1f})"
            print(f"  {r['object_id']}: fit={r['fit_status']} pose={r['pose_status']} B={pos_text} theta={theta_text}")
    # Keep every detection, including failed/rejected fits, in the per-object report.
    columns = ["image", "object_id", "class", "confidence", "fit_status", "pose_status", "calibration_status",
               "A_x_px", "A_y_px", "A_theta_deg", "B_x_px", "B_y_px", "B_theta_deg", "scale_px_per_mm",
               "delta_X_px", "delta_Y_px", "center_deviation_px", "angle_deviation_deg", "coverage", "median_fit_px", "p95_fit_px", "warnings"]
    with (REPORTS / "per_object.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        for r in records:
            a, b, d = r.get("pose_A_vision") or {}, r.get("pose_B_cad_reference") or {}, r.get("deviations") or {}
            writer.writerow({"image": r["image"], "object_id": r.get("object_id"), "class": r.get("class"), "confidence": r.get("confidence"),
                "fit_status": r.get("fit_status"), "pose_status": r.get("pose_status"), "calibration_status": r.get("calibration_status"),
                "A_x_px": a.get("x_px"), "A_y_px": a.get("y_px"), "A_theta_deg": a.get("theta_deg"),
                "B_x_px": b.get("x_px"), "B_y_px": b.get("y_px"), "B_theta_deg": b.get("theta_deg"), "scale_px_per_mm": b.get("scale_px_per_mm"),
                "delta_X_px": d.get("delta_X_px"), "delta_Y_px": d.get("delta_Y_px"), "center_deviation_px": d.get("center_deviation_px"),
                "angle_deviation_deg": d.get("angle_deviation_deg"), "coverage": b.get("boundary_coverage_within_3px"),
                "median_fit_px": b.get("median_boundary_distance_px"), "p95_fit_px": b.get("p95_boundary_distance_px"),
                "warnings": " | ".join(r.get("warnings", []))})
    stats = {"reference_label": "CAD reference deviations are provisional and are not physical ground truth",
             "calibration_status": "CALIBRATION_MISSING", "thresholds": {"fit_inlier_px": FIT_INLIER_PX,
             "mo_bia_min_coverage": .70, "mo_bia_max_median_fit_px": 4.0, "mo_bia_max_p95_fit_px": 8.0,
             "vanh_khuyen_min_coverage": .65, "vanh_khuyen_max_median_fit_px": 4.0,
             "status": "provisional; tune experimentally"}, "classes": {}}
    for name in CLASS_NAMES.values():
        group = [r for r in records if r.get("class") == name]
        valid = [r for r in group if r.get("deviations")]
        errors = [r["deviations"]["center_deviation_px"] for r in valid]
        angles = [r["deviations"]["angle_deviation_deg"] for r in valid if r["deviations"].get("angle_deviation_deg") is not None]
        stats["classes"][name] = {"detections": len(group), "successful_cad_fits": sum(r.get("fit_status") == "OK" for r in group),
            "rejected_fits": sum(r.get("fit_status") != "OK" for r in group), "comparable_pose_count": len(valid),
            "center_deviation_px": ({"mean": float(np.mean(errors)), "median": float(np.median(errors)), "p95": float(np.percentile(errors,95)), "max": float(np.max(errors)),
                "mae_X_px": float(np.mean([abs(r["deviations"]["delta_X_px"]) for r in valid])),
                "mae_Y_px": float(np.mean([abs(r["deviations"]["delta_Y_px"]) for r in valid])),
                "rmse_px": float(np.sqrt(np.mean(np.square(errors))))} if errors else None),
            "angle_deviation_deg": ({"mean": float(np.mean(angles)), "rmse": float(np.sqrt(np.mean(np.square(angles))))} if angles else None),
            "failure_summary": [r.get("warnings", []) for r in group if r.get("fit_status") != "OK" or r.get("pose_status") != "POSE_OK"]}
    (REPORTS / "summary_by_class.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved CAD reference outputs under {OUT}")
    print("Physical mm evaluation unavailable: no verified camera calibration was found.")


if __name__ == "__main__":
    main()
