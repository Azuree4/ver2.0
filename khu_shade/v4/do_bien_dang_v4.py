"""V4 red-channel subpixel contours, metric geometry and per-image setup checks."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.measure import find_contours

from fit_parts_v4 import fit_part
from do_bien_dang_v3 import HOLE_MIN, MIN_AREA, board_mask, channel
from geometry_v4 import (ROOT, load_calibration, plane_to_pixels, plate_corners,
                         plate_samples, project_to_top_plane, read_json,
                         marker_origin, register_origin, origin_record)

HEIGHTS = read_json(ROOT / "workpieces.json")
SETUP_TOL_PX = 3.0


def segment(img, ch="R"):
    C = channel(img, ch)
    bm = board_mask(img)
    v = C[bm > 0].astype(np.uint8).reshape(-1, 1)
    T0, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = ((C > T0) & (bm > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    border = (bm > 0) & (cv2.erode(bm, np.ones((3, 3), np.uint8)) == 0)
    components = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < MIN_AREA or (border & (lab == i)).any():
            continue
        pad = 8
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(C.shape[1], x + w + pad), min(C.shape[0], y + h + pad)
        sub = C[y0:y1, x0:x1]
        own = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        near = cv2.dilate(own, np.ones((11, 11), np.uint8)) > 0
        far = cv2.dilate(own, np.ones((7, 7), np.uint8)) == 0
        core = cv2.erode(own, np.ones((5, 5), np.uint8)) > 0
        if not core.any() or not (near & far).any():
            continue
        T = (np.median(sub[core]) + np.median(sub[near & far])) / 2
        s2 = np.where(near, sub, sub.min())
        contours = []
        for c in find_contours(s2, T):
            p = c[:, ::-1] + [x0, y0]
            q = p - p[0]
            a = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
            if a >= HOLE_MIN:
                contours.append((a, p))
        if not contours:
            continue
        contours.sort(key=lambda z: -z[0])
        outer = contours[0][1]
        inner = [p for a, p in contours[1:] if a > MIN_AREA]
        small = [p for a, p in contours[1:] if HOLE_MIN <= a < 150]
        components.append((i, outer, inner, small, T, [p for _, p in contours]))
    return components, float(T0)


def fit_component(component, K, D, H, camera_center, compensate):
    idx, outer, holes, marks, threshold, contours = component
    p32 = outer.astype(np.float32)
    box_area = np.prod(cv2.minAreaRect(p32)[1])
    guess = "chu_nhat" if not holes and cv2.contourArea(p32) > .88 * box_area else "tron_dac"
    if holes:
        guess = "vanh_khuyen" if len(holes) == 1 else "mo_bia"
    height = HEIGHTS[guess]["height_mm"] if compensate else 0

    def fit_at(z):
        def mm(p):
            return project_to_top_plane(p, K, D, H, camera_center, z)
        return fit_part(mm(outer), [mm(h) for h in holes], [mm(m) for m in marks])

    model = fit_at(height)
    actual_height = HEIGHTS[model["loai"]]["height_mm"] if compensate else 0
    if actual_height != height:
        height = actual_height
        model = fit_at(height)
        if HEIGHTS[model["loai"]]["height_mm"] != height:
            raise ValueError("height and final model disagree")

    def px(p):
        return plane_to_pixels(p, K, D, H, camera_center, height)

    o = model["center"]
    u = model.pop("direction")
    record = dict(component_id=idx, loai=model["loai"], tam_x_may_mm=o[0], tam_y_may_mm=o[1],
                  chieu_day_danh_dinh_mm=HEIGHTS[model["loai"]]["height_mm"], z_mm=height,
                  nguong_cuc_bo=threshold, status="ok")
    record["tam_x_px"], record["tam_y_px"] = px([o])[0]
    for key in ("rms_mm", "rms_inner_mm", "inlier_outer", "inlier_inner", "d_ngoai_mm", "d_trong_mm",
                "chieu_dai_mm", "chieu_rong_mm"):
        record[key] = model.get(key)
    overlay = dict(contours=contours, axes=None, corners=None)
    if u is not None:
        u = u / np.linalg.norm(u)
        v = np.array([-u[1], u[0]])
        overlay["axes"] = px([o, o + 14*u, o + 14*v])
        delta = overlay["axes"][1] - overlay["axes"][0]
        record.update(ux_x_may=u[0], ux_y_may=u[1], uy_x_may=v[0], uy_y_may=v[1],
                      goc_may_do=np.degrees(np.arctan2(u[1], u[0])),
                      goc_cuc_bo_do=np.degrees(np.arctan2(-delta[1], delta[0])),
                      se2=json.dumps([[u[0], v[0], o[0]], [u[1], v[1], o[1]], [0, 0, 1]]))
    if "corners_mm" in model:
        corners = px(model["corners_mm"])
        edges = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        sides = (edges[:2] + edges[2:]) / 2
        record.update(chieu_dai_px=max(sides), chieu_rong_px=min(sides), edge_ratios=json.dumps(model["edge_ratios"]))
        overlay["corners"] = corners
    else:
        angles = np.deg2rad(np.arange(360))
        unit = np.column_stack((np.cos(angles), np.sin(angles)))
        for key, field in (("outer_circle", "d_ngoai_px"), ("inner_circle", "d_trong_px")):
            if key in model:
                c, r = model[key]
                record[field] = 2 * np.linalg.norm(px(c + r*unit) - px([c]), axis=1).mean()
    return record, overlay


def measure(img, K, D, H, camera_center, ch="R", compensate_parallax=True):
    components, otsu = segment(img, ch)
    parts = []
    for component in components:
        try:
            record, overlay = fit_component(component, K, D, H, camera_center, compensate_parallax)
        except (ValueError, np.linalg.LinAlgError) as e:
            record = dict(component_id=component[0], loai="khong_xac_dinh", status=str(e))
            overlay = dict(contours=component[-1], axes=None, corners=None)
        parts.append((record, overlay))
    return parts, otsu


FIELDS = """anh hieu_chuan component_id loai status tam_x_px tam_y_px tam_x_may_mm tam_y_may_mm
d_ngoai_px d_ngoai_mm d_trong_px d_trong_mm chieu_dai_px chieu_dai_mm chieu_rong_px chieu_rong_mm
chieu_day_danh_dinh_mm z_mm rms_mm rms_inner_mm inlier_outer inlier_inner edge_ratios goc_cuc_bo_do
goc_may_do ux_x_may ux_y_may uy_x_may uy_y_may se2 nguong_cuc_bo""".split()


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw_machine_axes(canvas, origin):
    # Machine +Y points upward while image rows increase downward.
    x, y = np.rint(origin).astype(int)
    yellow = (0, 255, 255)
    for dx, dy, label, pos in [(85, 0, "+X", (x+92, y+7)), (0, -85, "+Y", (x-15, y-94))]:
        end = (x+dx, y+dy)
        for color, width in [((25, 28, 28), 5), (yellow, 2)]:
            cv2.arrowedLine(canvas, (x, y), end, color, width, cv2.LINE_AA, tipLength=.15)
            cv2.putText(canvas, label, pos, 0, .68, color, width, cv2.LINE_AA)
    cv2.drawMarker(canvas, (x, y), yellow, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)


def debug_image(img, parts, origin, label):
    canvas = img.copy()
    draw_machine_axes(canvas, origin)
    cv2.putText(canvas, label, (30, 45), 0, 1, (0, 255, 255), 2)
    for r, shapes in parts:
        def pixels(a):
            return np.rint(a).astype(np.int32)
        for contour in shapes["contours"]:
            cv2.polylines(canvas, [pixels(contour)], True, (0, 0, 255), 1)
        pos = pixels(shapes["contours"][0].mean(0))
        if r["status"] == "ok":
            pos = pixels([r["tam_x_px"], r["tam_y_px"]])
            cv2.drawMarker(canvas, pos, (255, 0, 0), cv2.MARKER_CROSS, 14, 2)
        if shapes["corners"] is not None:
            cv2.polylines(canvas, [pixels(shapes["corners"])], True, (255, 255, 0), 1)
        if shapes["axes"] is not None:
            o, x, y = pixels(shapes["axes"])
            for end, color in ((x, (255, 0, 255)), (y, (255, 255, 0))):
                cv2.arrowedLine(canvas, o, end, color, 2)
        dims = [f"{r[k]:.2f}" for k in ("d_ngoai_mm","d_trong_mm","chieu_dai_mm","chieu_rong_mm") if r.get(k) is not None]
        label_part = r["loai"] + " " + " / ".join(dims)
        cv2.putText(canvas, label_part, pos + [8, 0], 0, .48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label_part, pos + [8, 0], 0, .48, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main(files, output_dir, compensate_parallax, matched_control=False):
    from do_bien_dang_v3 import load_calibration as load_historical_calibration
    cal = read_json(ROOT / "homography_machine.json")
    setups = {"H9": (load_calibration(), np.array(cal["registration"]["plate_corners_raw_px"]))}
    if matched_control:
        background = cv2.imread(str(ROOT.parent / "raw/nen.jpg"))
        setups["H3_control"] = load_historical_calibration(), plate_corners(plate_samples(background))
    dest = Path(output_dir)
    files = list(map(Path, files))
    if any(p.parent.resolve() == dest.resolve() for p in files):
        raise ValueError("Choose an output directory separate from the source images")
    if len({p.stem.lower() for p in files}) != len(files):
        raise ValueError("Duplicate image stems would overwrite annotated images")
    dest.mkdir(parents=True, exist_ok=True)
    rows, audit = [], []
    mode = "top" if compensate_parallax else "none"
    for path in files:
        img = cv2.imread(str(path))
        entry = dict(anh=path.stem, status="excluded", reason="plate_landmarks_mismatch")
        audit.append(entry)
        output = dest / (path.stem + "_ketqua.png")
        if img is None:
            entry["reason"] = "unreadable"
        else:
            try:
                actual = plate_corners(plate_samples(img))
            except ValueError as e:
                entry["reason"] = str(e)
            else:
                for name, (geometry, reference) in setups.items():
                    drift = float(np.linalg.norm(actual - reference, axis=1).max())
                    entry[name + "_max_px"] = drift
                    if drift > SETUP_TOL_PX:
                        continue
                    K, D, H, _, C = geometry
                    marker = marker_origin(img, actual[3])
                    K, D, H, C = register_origin((K, D, H, C), marker)
                    entry.update(origin_record(marker, (K, D, H, C)))
                    parts, otsu = measure(img, K, D, H, C, compensate_parallax=compensate_parallax)
                    rows.extend(dict(anh=path.stem, hieu_chuan=name, **r) for r, _ in parts)
                    entry.update(status="processed", reason="", hieu_chuan=name, otsu=otsu, n=len(parts))
                    origin = [entry["O_x_px"], entry["O_y_px"]]
                    canvas = debug_image(img, parts, origin, name + " / " + mode)
                    if not cv2.imwrite(str(output), canvas):
                        raise OSError(output)
                    break
        if entry["status"] == "excluded" and output.is_file():
            output.unlink()  # stale annotated output of this same input
    write_csv(dest / "ket_qua.csv", FIELDS, rows)
    write_csv(dest / "kiem_tra_anh.csv", "anh status reason hieu_chuan H9_max_px H3_control_max_px otsu n nguon_O O_x_px O_y_px".split(), audit)
    print(dest.name, mode, len(audit), "images,", len(rows), "components")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT.parent / "raw")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallax", choices=("none", "top"), required=True)
    parser.add_argument("--matched-control", action="store_true", help="Allow V3 only for its original two datasets")
    args = parser.parse_args()
    if args.matched_control and args.input.resolve() not in [(ROOT.parent / d).resolve() for d in ("raw", "anh_phoi")]:
        parser.error("historical control only supports original raw and anh_phoi folders")
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        parser.error("no input images")
    main(files, args.output, args.parallax == "top", args.matched_control)
