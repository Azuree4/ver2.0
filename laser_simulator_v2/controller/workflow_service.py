from __future__ import annotations
from pathlib import Path
from calibration.camera_calibration import CameraCalibration
from calibration.homography import HomographyCalibration
from calibration.coordinate_transform import CoordinateTransformer
from geometry.contour_builder import ContourBuilder
from geometry.safe_region import SafeRegionBuilder
from geometry.polygon_operations import GeometryProcessingError
from jobs.fit_engine import AutoFitEngine, FitStatus, UserSettings
from jobs.models import EngravingJob
from dataclasses import replace
from uuid import uuid4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def load_app_config():
    try:
        import yaml
    except ImportError:
        # Preserve the V2 calibration path even when optional PyYAML is not installed.
        return {
            "machine": {"bed_width_mm": 300.0, "bed_height_mm": 300.0,
                        "origin": "bottom_left", "x_positive": "right", "y_positive": "up", "units": "mm"},
            "calibration": {
                "enabled": True, "khu_shade_v3": True,
                "camera_file": "../../khu_shade/v3/camera_calibration_KD_reference.json",
                "homography_file": "../../khu_shade/v3/homography_machine.json",
                "homography_pixel_space": "undistorted",
            },
            "geometry": {
                "safety_margin_mm": {"vanh_khuyen": 0.0, "mo_bia": 0.0,
                                     "hinh_chu_nhat": 0.0, "tron_dac": 0.0},
                "forbidden_regions_mm": {},
            },
            "engraving": {"speed_mm_s": 20.0, "power_percent": 25.0, "passes": 1},
        }
    with (ROOT / "config" / "app_config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _transformer(config):
    cal = config.get("calibration", {})
    base = ROOT / "config"
    camera = None
    homography = None
    if cal.get("khu_shade_v3", False):
        import json
        camera_path = base / cal["camera_file"]
        homography_path = base / cal["homography_file"]
        camera_data = json.loads(camera_path.read_text(encoding="utf-8-sig"))
        hom_data = json.loads(homography_path.read_text(encoding="utf-8-sig"))
        camera = CameraCalibration(
            camera_matrix=camera_data["camera_matrix"],
            dist_coeffs=camera_data["distortion_coefficients"],
            image_size=tuple(hom_data["image_size"]), reprojection_error_px=0.0,
        )
        H = hom_data["homography_undistorted_pixel_to_machine_mm"]
        homography = HomographyCalibration(
            matrix=H, pixel_space="undistorted", reprojection_rms_mm=0.1581,
            max_reprojection_error_mm=0.0, inlier_count=54,
            point_errors_mm=(), image_size=tuple(hom_data["image_size"]),
        )
    else:
        camera = CameraCalibration.load(base / cal["camera_file"]) if cal.get("camera_file") and (base / cal["camera_file"]).is_file() else None
        homography = HomographyCalibration.load(base / cal["homography_file"]) if cal.get("homography_file") and (base / cal["homography_file"]).is_file() else None
    return CoordinateTransformer.from_config(config, homography=homography, camera_calibration=camera)


def _apply_top_plane(points_mm, camera_center, thickness_mm):
    import numpy as np
    points = np.asarray(points_mm, dtype=float)
    factor = (float(camera_center[2]) - float(thickness_mm)) / float(camera_center[2])
    return np.asarray(camera_center[:2], dtype=float) + (points - np.asarray(camera_center[:2], dtype=float)) * factor

def auto_fit_all(workpieces, assignments, designs, settings_by_id):
    config = load_app_config()
    transformer = _transformer(config)
    if not transformer.enabled:
        reason = "Chưa hiệu chuẩn: Auto Fit cần calibration.enabled và homography đã đo."
        return {
            "blocked": True,
            "config": config,
            "transformer": transformer,
            "workpieces": {},
            "safe_regions": {},
            "jobs": [],
            "fits": {},
            "failures": {wp.instance_id: (reason,) for wp in workpieces},
        }
    builder, safe_builder = ContourBuilder(transformer), SafeRegionBuilder.from_config(config.get("geometry", {}))
    machine_wps, safe_regions, jobs, settings = {}, {}, [], {}
    failures = {}
    for wp in workpieces:
        design_id = assignments.get(wp.instance_id)
        if not design_id:
            failures[wp.instance_id] = ("Chưa gán design cho phôi.",)
            continue
        design = designs.get(design_id)
        if design is None:
            failures[wp.instance_id] = ("Design đã gán không còn tồn tại.",)
            continue
        if (
            wp.class_name in {"vanh_khuyen", "mo_bia"}
            and not wp.metadata.get("hole_boundary_verified", False)
        ):
            failures[wp.instance_id] = (
                "Chưa xác minh biên lỗ; không thể tạo vùng khắc an toàn.",
            )
            continue
        if wp.status != "OK":
            failures[wp.instance_id] = (f"Phôi không hợp lệ: {wp.status} {wp.error}".strip(),)
            continue
        try:
            tr = transformer.transform_workpiece(wp)
            if config.get("calibration", {}).get("khu_shade_v3"):
                import json
                pose_path = ROOT.parent / "khu_shade" / "v3" / "camera_pose_v3.json"
                camera_center = json.loads(pose_path.read_text(encoding="utf-8-sig"))["camera_center_C_xyz_mm"]
                thickness = float(wp.metadata.get("measurements", {}).get("chieu_day_danh_dinh_mm") or 2.0)
                if tr.center_xy is not None:
                    tr.center_xy = tuple(_apply_top_plane([tr.center_xy], camera_center, thickness)[0])
                if tr.contour_xy is not None:
                    tr.contour_xy = _apply_top_plane(tr.contour_xy, camera_center, thickness)
            if tr.center_xy is None or tr.angle_deg is None or tr.validation is None or not tr.validation.valid:
                failures[wp.instance_id] = tuple(tr.validation.errors if tr.validation else ("Pose machine không hợp lệ.",))
                continue
            m = replace(wp, origin_xy_mm=tr.center_xy, angle_deg=tr.angle_deg, metadata={**wp.metadata, "machine_pose": {"center_xy_mm": tr.center_xy, "angle_deg": tr.angle_deg}})
            if config.get("calibration", {}).get("khu_shade_v3"):
                from shapely.geometry import Polygon
                from geometry.polygon_operations import make_valid_polygonal, polygonal_parts
                outer_source = wp.metadata.get("annular_outer_contour_px", wp.contour)
                inner_sources = (
                    [wp.metadata["annular_inner_contour_px"]]
                    if wp.class_name in {"vanh_khuyen", "mo_bia"}
                    and "annular_inner_contour_px" in wp.metadata
                    else wp.metadata.get("inner_contours_px", [])
                )
                outer_points = transformer.transform_points(
                    np.asarray(outer_source).reshape(-1, 2),
                    image_size=wp.metadata.get("image_size_px"),
                )
                outer_points = _apply_top_plane(outer_points, camera_center, thickness)
                outer = make_valid_polygonal(Polygon(outer_points))
                inner_parts = []
                for hole in inner_sources:
                    points = transformer.transform_points(hole.reshape(-1, 2), image_size=wp.metadata.get("image_size_px"))
                    points = _apply_top_plane(points, camera_center, thickness)
                    inner_parts.append(make_valid_polygonal(Polygon(points)))
                if wp.class_name in {"vanh_khuyen", "mo_bia"} and wp.center_xy_px is not None:
                    center_px = np.asarray(wp.center_xy_px, dtype=float)
                    nearby_px = np.vstack((center_px, center_px + (1, 0), center_px + (0, 1)))
                    nearby_mm = transformer.transform_points(nearby_px, image_size=wp.metadata.get("image_size_px"))
                    nearby_mm = _apply_top_plane(nearby_mm, camera_center, thickness)
                    one_pixel_mm = max(float(np.linalg.norm(nearby_mm[j] - nearby_mm[0])) for j in (1, 2))
                    outer = make_valid_polygonal(outer.buffer(-one_pixel_mm))
                    inner_parts = [make_valid_polygonal(hole.buffer(one_pixel_mm)) for hole in inner_parts]
                holes = [list(part.exterior.coords) for geom_hole in inner_parts for part in polygonal_parts(geom_hole)]
                complete = make_valid_polygonal(Polygon(list(outer.exterior.coords), holes)) if holes else outer
                from geometry.contour_builder import WorkpieceGeometry
                geom = WorkpieceGeometry(wp.instance_id, wp.class_name, outer, tuple(inner_parts), complete)
            else:
                geom = builder.build(m)
            safe = safe_builder.build(geom)
            machine_wps[wp.instance_id], safe_regions[wp.instance_id] = m, safe
            job = EngravingJob(f"job-{uuid4().hex[:10]}", m, design, float(config["engraving"]["speed_mm_s"]), float(config["engraving"]["power_percent"]), int(config["engraving"].get("passes", 1)))
            jobs.append(job)
            fit_settings = settings_by_id.get(wp.instance_id, UserSettings())
            if (fit_settings.strategy.value == "MAX_SIZE_FIT"
                    and fit_settings.max_position_candidates <= 180
                    and fit_settings.position_step_mm is None):
                min_x, min_y, max_x, max_y = safe.safe_region.bounds
                fit_settings = replace(
                    fit_settings,
                    position_step_mm=max(max_x - min_x, max_y - min_y) / 10.0,
                )
            if fit_settings.anchor_mode != "CENTER":
                min_x, min_y, max_x, max_y = safe.safe_region.bounds
                anchor_x = (min_x + max_x) / 2
                anchor_y = (min_y + max_y) / 2
                if fit_settings.anchor_mode == "X-": anchor_x = min_x + (max_x - min_x) * 0.25
                if fit_settings.anchor_mode == "X+": anchor_x = min_x + (max_x - min_x) * 0.75
                if fit_settings.anchor_mode == "Y-": anchor_y = min_y + (max_y - min_y) * 0.25
                if fit_settings.anchor_mode == "Y+": anchor_y = min_y + (max_y - min_y) * 0.75
                fit_settings = replace(
                    fit_settings, strategy="USER_POSITION_FIT",
                    user_position_xy_mm=(anchor_x, anchor_y),
                )
            settings[job.job_id] = fit_settings
        except Exception as exc:
            failures[wp.instance_id] = (str(exc),)
    fits = AutoFitEngine().fit_jobs(jobs, safe_regions, settings)
    for job in jobs:
        fit = fits[job.job_id]
        if not fit.success: failures[job.workpiece.instance_id] = fit.errors
    return {"config": config, "transformer": transformer, "workpieces": machine_wps, "safe_regions": safe_regions, "jobs": jobs, "fits": fits, "failures": failures}

def validate_all(state, workpieces):
    from geometry.collision_checker import CollisionChecker
    from geometry.validation import validate_design_bounds
    config = state["config"]
    result = {}
    for wp in workpieces:
        errors = list(state["failures"].get(wp.instance_id, ()))
        job = next((j for j in state["jobs"] if j.workpiece.instance_id == wp.instance_id), None)
        fit = state["fits"].get(job.job_id) if job else None
        if job and fit and fit.success:
            safe = state["safe_regions"].get(wp.instance_id)
            checked = CollisionChecker().check(fit.geometry_mm, safe)
            bounds = validate_design_bounds(fit.geometry_mm, config["machine"]["bed_width_mm"], config["machine"]["bed_height_mm"])
            errors.extend(checked.errors); errors.extend(bounds.errors)
        elif job and fit:
            errors.extend(fit.errors)
        elif not errors:
            errors.append("Chưa có job/design được gán.")
        result[wp.instance_id] = {"valid": not errors, "errors": tuple(dict.fromkeys(errors))}
    return result

