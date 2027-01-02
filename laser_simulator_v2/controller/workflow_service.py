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
from math import pi
from shapely import segmentize, transform as shapely_transform
from shapely.affinity import scale as scale_geometry
from shapely.geometry import Point
from shapely.ops import unary_union
from geometry.collision_checker import CollisionChecker

ROOT = Path(__file__).resolve().parents[1]

def load_app_config():
    try:
        import yaml
    except ImportError:
        # Preserve the V2 calibration path even when optional PyYAML is not installed.
        return {
            "camera": {"index": 1, "frame_width": 1920, "frame_height": 1080},
            "machine": {"bed_width_mm": 300.0, "bed_height_mm": 300.0,
                        "origin": "bottom_left", "x_positive": "right", "y_positive": "up", "units": "mm"},
            "calibration": {
                "enabled": True, "khu_shade_v4": True,
                "camera_file": "../../khu_shade/camera_calibration_KD_reference.json",
                "homography_file": "../../khu_shade/v4/homography_machine.json",
                "homography_pixel_space": "undistorted",
            },
            "geometry": {
                "safety_margin_mm": {"vanh_khuyen": 0.0, "mo_bia": 0.0,
                                     "hinh_chu_nhat": 0.5, "tron_dac": 0.0},
                "forbidden_regions_mm": {},
            },
            "engraving": {"speed_mm_s": 20.0, "power_percent": 25.0, "passes": 1},
        }
    with (ROOT / "config" / "app_config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _transformer(config, matrix=None):
    cal = config.get("calibration", {})
    base = ROOT / "config"
    camera = None
    homography = None
    if cal.get("khu_shade_v4", False):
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
        H = matrix if matrix is not None else hom_data["homography_undistorted_pixel_to_machine_mm"]
        homography = HomographyCalibration(
            matrix=H, pixel_space="undistorted", reprojection_rms_mm=hom_data["fit_error_inlier_mm"]["rms"],
            max_reprojection_error_mm=hom_data["fit_error_inlier_mm"]["max"], inlier_count=hom_data["inliers"],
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


def _curve_text_on_annulus(geometry, center_xy, inner_radius, outer_radius, center_angle_deg, safe_region, locator_angles=()):
    """Map a horizontal vector string onto the safe annular arc around machine O."""
    if geometry is None or geometry.is_empty or outer_radius <= inner_radius:
        return None
    min_x, min_y, max_x, max_y = geometry.bounds
    width, height = max_x - min_x, max_y - min_y
    if width <= 1e-9 or height <= 1e-9:
        return None
    mid_radius = (inner_radius + outer_radius) / 2.0
    radial_span = outer_radius - inner_radius
    max_arc = 2.0 * pi * mid_radius * 0.82
    factor = min(radial_span * 0.86 / height, max_arc / width)
    center_x, center_y = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    theta0 = np.radians(float(center_angle_deg))
    checker = CollisionChecker()
    for _ in range(12):
        sized = scale_geometry(geometry, xfact=factor, yfact=factor, origin=(center_x, center_y))
        sized = segmentize(sized, max_segment_length=0.2)
        half_span = width * factor / (2.0 * mid_radius)
        hole_half_span = np.arcsin(min(0.95, 1.0 / max(mid_radius, 1.01)))
        candidate_angles = [theta0]
        for offset_deg in range(10, 181, 10):
            candidate_angles.extend((theta0 + np.radians(offset_deg), theta0 - np.radians(offset_deg)))
        angle = next((candidate for candidate in candidate_angles if all(
            abs((candidate - locator + pi) % (2.0 * pi) - pi) > half_span + hole_half_span
            for locator in locator_angles
        )), None) if locator_angles else theta0
        if angle is None:
            factor *= 0.88
            continue

        def map_coordinates(coordinates):
            values = np.asarray(coordinates, dtype=np.float64)
            x = values[:, 0] - center_x
            y = values[:, 1] - center_y
            theta = angle - x / mid_radius
            radius = mid_radius + y
            return np.column_stack((
                float(center_xy[0]) + radius * np.cos(theta),
                float(center_xy[1]) + radius * np.sin(theta),
            ))

        curved = shapely_transform(sized, map_coordinates)
        if checker.check(curved, safe_region).valid:
            return curved, factor
        factor *= 0.88
    return None

def prepare_surface(wp, transformer, config):
    if not transformer.enabled:
        raise ValueError("Calibration unavailable")
    if wp.class_name in {"mo_bia", "vanh_khuyen"} and not wp.metadata.get("hole_boundary_verified"):
        raise ValueError("Hole boundary unverified")
    if wp.status != "OK":
        raise ValueError(f"{wp.status} {wp.error}".strip())
    safe_builder = SafeRegionBuilder.from_config(config.get("geometry", {}))
    if "homography" in wp.metadata:
        transformer = _transformer(config, wp.metadata["homography"])
    tr = transformer.transform_workpiece(wp)
    if config.get("calibration", {}).get("khu_shade_v4"):
        camera_center = wp.metadata.get("camera_center")
        if camera_center is None:
            from vision.vision_adapter import VisionAdapter
            camera_center = VisionAdapter().camera_center
        thickness = float(wp.metadata.get("measurements", {}).get("chieu_day_danh_dinh_mm") or 2.0)
        if tr.center_xy is not None:
            tr.center_xy = tuple(_apply_top_plane([tr.center_xy], camera_center, thickness)[0])
        if tr.contour_xy is not None:
            tr.contour_xy = _apply_top_plane(tr.contour_xy, camera_center, thickness)
        if "v4_record" in wp.metadata:
            tr.center_xy = wp.origin_xy_mm
            tr.angle_deg = wp.metadata["v4_record"].get("goc_may_do")
    if tr.angle_deg is None and wp.class_name in {"vanh_khuyen", "tron_dac"}:
        tr.angle_deg = 0.0
    if tr.center_xy is None or tr.angle_deg is None or tr.validation is None or not tr.validation.valid:
        raise ValueError("; ".join(tr.validation.errors) if tr.validation and tr.validation.errors else "Missing machine pose")
    m = replace(wp, origin_xy_mm=tr.center_xy, angle_deg=tr.angle_deg, metadata={**wp.metadata, "machine_pose": {"center_xy_mm": tr.center_xy, "angle_deg": tr.angle_deg}})
    fit_pixel_margin_mm = 0.0
    if config.get("calibration", {}).get("khu_shade_v4"):
        from shapely.geometry import Polygon
        from geometry.polygon_operations import make_valid_polygonal
        outer_source = wp.contour if wp.class_name == "mo_bia" else wp.metadata.get("annular_outer_contour_px", wp.contour)
        inner_sources = (
            [wp.metadata["annular_inner_contour_px"]]
            if wp.class_name in {"vanh_khuyen", "mo_bia"}
            and "annular_inner_contour_px" in wp.metadata
            else wp.metadata.get("inner_contours_px", [])
        )
        def top_polygon(contour):
            points = transformer.transform_points(
                np.asarray(contour).reshape(-1, 2), image_size=wp.metadata.get("image_size_px"))
            return make_valid_polygonal(Polygon(_apply_top_plane(points, camera_center, thickness)))

        outer = top_polygon(outer_source)
        if outer_source is not wp.contour:
            outer = make_valid_polygonal(outer.intersection(top_polygon(wp.contour)))
        inner_parts = [top_polygon(hole) for hole in inner_sources]
        locator_keepouts = []
        locator_angles = []
        if wp.class_name in {"mo_bia", "vanh_khuyen"} and "annular_inner_contour_px" in wp.metadata:
            for contour in wp.metadata.get("inner_contours_px", ()):
                measured = top_polygon(contour)
                if measured.intersects(inner_parts[0]):
                    inner_parts[0] = make_valid_polygonal(inner_parts[0].union(measured))
                else:
                    locator_keepouts.append(measured)
        if wp.class_name in {"vanh_khuyen", "mo_bia"} and wp.center_xy_px is not None:
            center_px = np.asarray(wp.center_xy_px, dtype=float)
            nearby_px = np.vstack((center_px, center_px + (1, 0), center_px + (0, 1)))
            nearby_mm = transformer.transform_points(nearby_px, image_size=wp.metadata.get("image_size_px"))
            nearby_mm = _apply_top_plane(nearby_mm, camera_center, thickness)
            one_pixel_mm = max(float(np.linalg.norm(nearby_mm[j] - nearby_mm[0])) for j in (1, 2))
            fit_pixel_margin_mm = one_pixel_mm
            outer = make_valid_polygonal(outer.buffer(-one_pixel_mm))
            inner_parts = [make_valid_polygonal(hole.buffer(one_pixel_mm)) for hole in inner_parts]
            locator_contours = wp.metadata.get("locator_contours_px", ())
            for index, locator_px in enumerate(wp.metadata.get("locator_points_px", [])):
                locator_mm = transformer.transform_points(
                    np.asarray(locator_px, dtype=float),
                    image_size=wp.metadata.get("image_size_px"),
                ).reshape(2)
                locator_mm = _apply_top_plane([locator_mm], camera_center, thickness)[0]
                locator_angle = float(np.arctan2(
                    locator_mm[1] - tr.center_xy[1],
                    locator_mm[0] - tr.center_xy[0],
                ))
                locator_angles.append(locator_angle)
                hole = (top_polygon(locator_contours[index]) if index < len(locator_contours)
                        else Point(locator_mm).buffer(1.0))
                locator_keepout = hole.buffer(2.0 + one_pixel_mm)
                if outer.intersects(locator_keepout):
                    locator_keepouts.append(locator_keepout)
        all_cuts = [*inner_parts, *locator_keepouts]
        complete = make_valid_polygonal(
            outer.difference(unary_union(all_cuts))
        ) if all_cuts else outer
        from geometry.contour_builder import WorkpieceGeometry
        geom = WorkpieceGeometry(wp.instance_id, wp.class_name, outer, tuple(inner_parts), complete)
        m = replace(m, metadata={
            **m.metadata, "fit_pixel_margin_mm": fit_pixel_margin_mm,
            "locator_angles_rad": tuple(locator_angles),
        })
    else:
        geom = ContourBuilder(transformer).build(m)
    safe = safe_builder.build(
        geom,
        forbidden_regions_mm=tuple(
            safe_builder.forbidden.get(wp.class_name, ()) + tuple(locator_keepouts)
        ) if config.get("calibration", {}).get("khu_shade_v4") else None,
    )
    return m, safe

def auto_fit_all(workpieces, assignments, designs, settings_by_id, placements=None, layers=None):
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
    interactive = placements is not None
    placements = dict(placements or {})
    machine_wps, safe_regions, jobs, settings = {}, {}, [], {}
    failures = {}
    curved_text_settings = {}
    layers = layers or {}
    instances = [(wp, key) for wp in workpieces for key in layers.get(wp.instance_id, (wp.instance_id,))]
    for wp, layer_key in instances:
        design_id = assignments.get(layer_key)
        if not design_id:
            failures[wp.instance_id] = ("Chưa gán design cho phôi.",)
            continue
        design = designs.get(design_id)
        if design is None:
            failures[wp.instance_id] = ("Design đã gán không còn tồn tại.",)
            continue
        try:
            if wp.instance_id in machine_wps:
                m, safe = machine_wps[wp.instance_id], safe_regions[wp.instance_id]
            else:
                m, safe = prepare_surface(wp, transformer, config)
            machine_wps[wp.instance_id], safe_regions[wp.instance_id] = m, safe
            if not safe.valid:
                failures[wp.instance_id] = safe.errors
                continue
            job = EngravingJob(f"job-{uuid4().hex[:10]}", m, design, float(config["engraving"]["speed_mm_s"]), float(config["engraving"]["power_percent"]), int(config["engraving"].get("passes", 1)))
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
            if (
                not interactive and wp.class_name in {"vanh_khuyen", "mo_bia"}
                and getattr(design, "metadata", {}).get("format") == "text-outline"
            ):
                curved_text_settings[job.job_id] = fit_settings
                fit_settings = replace(
                    fit_settings, relative_angle_deg=0.0, workpiece_angle_deg=0.0
                )
            settings[job.job_id] = fit_settings
            job.metadata["layer_key"] = layer_key
            jobs.append(job)
        except Exception as exc:
            failures[wp.instance_id] = (str(exc),)
    from design.design_model import VectorEngravingDesign
    from design.local_placement import LocalPlacement, fit_annular, frame_fits, is_annular, rotate_xy
    from shapely.geometry import box
    automatic_jobs = []
    for job in jobs:
        layer_key = job.metadata["layer_key"]
        if layer_key in placements:
            continue
        if interactive and isinstance(job.design, VectorEngravingDesign):
            if is_annular(job.workpiece):
                key = job.workpiece.instance_id
                placements[layer_key] = fit_annular(job.design.geometry, job.workpiece, safe_regions[key]) or LocalPlacement()
                continue
            frame = box(*job.design.geometry.bounds)
            if frame.area:
                job = replace(job, design=replace(job.design, geometry=frame))
        automatic_jobs.append(job)
    fits = AutoFitEngine().fit_jobs(automatic_jobs, safe_regions, settings)
    for job in jobs:
        wp = job.workpiece
        layer_key = job.metadata["layer_key"]
        pose = placements.get(layer_key)
        if interactive and pose is None and fits[job.job_id].success:
            auto = fits[job.job_id]
            dx, dy = rotate_xy(np.asarray(auto.position_xy_mm) - wp.origin_xy_mm, -wp.angle_deg)
            pose = LocalPlacement(dx, dy, auto.angle_deg - wp.angle_deg, auto.scale)
        if pose is not None:
            from jobs.fit_engine import FitResult
            geometry, corners = pose.project(job.design.geometry, wp)
            valid = frame_fits(corners, safe_regions[wp.instance_id])
            fit = FitResult(FitStatus.FITTED if valid else FitStatus.NO_VALID_PLACEMENT,
                            wp.instance_id, job.design.design_id, job.job_id, geometry,
                            tuple(pose.world_center(wp)), pose.scale, wp.angle_deg + pose.angle,
                            errors=() if valid else ("Out of Bounds",))
            fit.metadata["layer_key"] = layer_key
            fit.metadata["local_placement"] = pose
            fits[job.job_id] = fit
            if not valid:
                failures[wp.instance_id] = fit.errors
            continue
        fit = fits[job.job_id]
        if (
            not interactive and job.workpiece.class_name in {"vanh_khuyen", "mo_bia"}
            and getattr(job.design, "metadata", {}).get("format") == "text-outline"
        ):
            measurements = job.workpiece.metadata.get("measurements", {})
            outer_diameter = measurements.get("d_ngoai_mm")
            inner_diameter = measurements.get("d_trong_mm")
            if outer_diameter is not None and inner_diameter is not None:
                margin = float(job.workpiece.metadata.get("fit_pixel_margin_mm", 0.0))
                inner_radius = float(inner_diameter) / 2.0 + margin
                outer_radius = float(outer_diameter) / 2.0 - margin
                fit_settings = curved_text_settings.get(
                    job.job_id,
                    settings_by_id.get(job.workpiece.instance_id, UserSettings()),
                )
                anchor_angles = {"CENTER": 90.0, "Y+": 90.0, "Y-": -90.0, "X+": 0.0, "X-": 180.0}
                orientation = float(fit_settings.relative_angle_deg)
                curved_result = _curve_text_on_annulus(
                    job.design.geometry,
                    job.workpiece.origin_xy_mm,
                    inner_radius,
                    outer_radius,
                    anchor_angles.get(fit_settings.anchor_mode, 90.0) + orientation,
                    safe_regions[job.workpiece.instance_id],
                    job.workpiece.metadata.get("locator_angles_rad", ()),
                )
                if curved_result is None:
                    fit.status = FitStatus.NO_VALID_PLACEMENT
                    fit.geometry_mm = None
                    fit.errors = ("Không uốn vừa được text vào cung tròn an toàn của phôi.",)
                    failures[job.workpiece.instance_id] = fit.errors
                else:
                    curved, curve_scale = curved_result
                    fit.status = FitStatus.FITTED
                    fit.geometry_mm = curved
                    fit.errors = ()
                    fit.position_xy_mm = job.workpiece.origin_xy_mm
                    fit.scale = curve_scale
                    fit.angle_deg = anchor_angles.get(fit_settings.anchor_mode, 90.0) + orientation
                    fit.metadata["curved_text_on_annulus"] = True
                    source_height = float(job.design.geometry.bounds[3] - job.design.geometry.bounds[1])
                    fit.metadata["fitted_text_height_mm"] = source_height * curve_scale
        if not fit.success: failures[job.workpiece.instance_id] = fit.errors
    return {"config": config, "transformer": transformer, "workpieces": machine_wps, "safe_regions": safe_regions, "jobs": jobs, "fits": fits, "failures": failures}

def validate_all(state, workpieces):
    from geometry.collision_checker import CollisionChecker
    from geometry.validation import validate_design_bounds
    config = state["config"]
    result = {}
    for wp in workpieces:
        errors = list(state["failures"].get(wp.instance_id, ()))
        jobs = [job for job in state["jobs"] if job.workpiece.instance_id == wp.instance_id]
        for job in jobs:
            fit = state["fits"].get(job.job_id) if job else None
            if job and fit and fit.success:
                safe = state["safe_regions"].get(wp.instance_id)
                checked = CollisionChecker().check(fit.geometry_mm, safe)
                bounds = validate_design_bounds(fit.geometry_mm, config["machine"]["bed_width_mm"], config["machine"]["bed_height_mm"])
                errors.extend(checked.errors); errors.extend(bounds.errors)
            elif job and fit:
                errors.extend(fit.errors)
        if not jobs and not errors:
            errors.append("Chưa có job/design được gán.")
        result[wp.instance_id] = {"valid": not errors, "errors": tuple(dict.fromkeys(errors))}
    return result

