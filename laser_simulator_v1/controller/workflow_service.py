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

ROOT = Path(__file__).resolve().parents[1]

def load_app_config():
    try:
        import yaml
    except ImportError:
        # Keep the desktop shell usable; these conservative defaults disable calibration.
        return {"machine": {"bed_width_mm": 300.0, "bed_height_mm": 300.0, "origin": "bottom_left", "x_positive": "right", "y_positive": "up", "units": "mm"}, "calibration": {"enabled": False}, "geometry": {"safety_margin_mm": {"vanh_khuyen": 0.0, "mo_bia": 0.0, "hinh_chu_nhat": 0.0}, "forbidden_regions_mm": {}}, "engraving": {"speed_mm_s": 20.0, "power_percent": 25.0, "passes": 1}}
    with (ROOT / "config" / "app_config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _transformer(config):
    cal = config.get("calibration", {})
    base = ROOT / "config"
    camera = CameraCalibration.load(base / cal.get("camera_file", "")) if cal.get("camera_file") and (base / cal["camera_file"]).is_file() else None
    homography = HomographyCalibration.load(base / cal.get("homography_file", "")) if cal.get("homography_file") and (base / cal["homography_file"]).is_file() else None
    return CoordinateTransformer.from_config(config, homography=homography, camera_calibration=camera)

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
            if tr.center_xy is None or tr.angle_deg is None or tr.validation is None or not tr.validation.valid:
                failures[wp.instance_id] = tuple(tr.validation.errors if tr.validation else ("Pose machine không hợp lệ.",))
                continue
            m = replace(wp, origin_xy_mm=tr.center_xy, angle_deg=tr.angle_deg, metadata={**wp.metadata, "machine_pose": {"center_xy_mm": tr.center_xy, "angle_deg": tr.angle_deg}})
            geom = builder.build(m)
            safe = safe_builder.build(geom)
            machine_wps[wp.instance_id], safe_regions[wp.instance_id] = m, safe
            job = EngravingJob(f"job-{uuid4().hex[:10]}", m, design, float(config["engraving"]["speed_mm_s"]), float(config["engraving"]["power_percent"]), int(config["engraving"].get("passes", 1)))
            jobs.append(job)
            settings[job.job_id] = settings_by_id.get(wp.instance_id, UserSettings())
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

