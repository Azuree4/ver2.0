# Laser Simulator V1

Desktop app for simulating a laser engraving workflow. It opens images, runs the existing YOLO11-seg/OpenCV pipeline, shows per-instance results, and overlays contours and pose axes in a three-column PySide6 interface. Workpiece-to-design Auto-Fit, G-code generation, and hardware control are outside this phase.

## Setup

From this directory:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python main.py

On macOS/Linux, activate the virtual environment and run python main.py.

## Modules

- controller: UI-independent coordination and image worker
- ui: MainWindow and image workspace widgets
- workpiece, design, jobs: domain dataclasses
- geometry: contour conversion, safe-region Boolean operations, preview, and exact collision checks
- config: YAML loader and app settings
- vision: detector, pose dispatcher, adapter, and QThread worker
- simulation: future preview/simulation layer
- calibration: camera and machine calibration assets

Image decoding and recognition run in QThreads and return through Qt signals, so they do not block the event loop. The adapter loads the unchanged project-level 12_03.py and calls its infer_detections, process_ring, process_tab, process_rectangle, and coordinate conversion helpers. The model defaults to ../runs/segment/yolo11n_custom/weights/best.pt relative to the project root.

Each detection receives a frame-local ID such as WP-001. Contours and centers use OpenCV image coordinates (top-left origin); angle_deg follows the legacy CSV convention (bottom-left origin, counter-clockwise). The legacy pipeline does not provide an independent pose confidence, so pose_confidence remains None and is shown as unavailable rather than inferred from detection confidence.

The original 12_03.py remains at the project root and is not modified. Click Detect Workpieces after opening an image. Select an item in Object List to highlight it and inspect its values in Properties Panel. Failures are shown in Processing Log and on the corresponding workpiece status.

## Camera and machine coordinates

Calibration helpers live in calibration/. Capture at least five chessboard views at the camera's working resolution, then call calibrate_camera_from_chessboards(paths, (inner_columns, inner_rows), square_size_mm). This estimates the intrinsic matrix and lens distortion and reports reprojection error in pixels. Save the result as JSON with CameraCalibration.save().

For the camera-to-bed mapping, provide at least four measured point pairs: camera pixels and their measured machine positions in millimeters. Machine points must use the configured bottom-left origin, X right and Y up. Call fit_homography(image_points_px, machine_points_mm, camera_calibration=...) to fit and measure residuals; when camera_calibration is supplied, the fitted source is tagged as undistorted and the transformer will undistort incoming points first. No pixels-per-millimeter ratio is guessed.

The homography models one flat plane. Keep the camera fixed and calibrate on the same plane/height as the workpiece surface; a height change can shift measured coordinates and needs its own calibration or a separate geometric correction.

CoordinateTransformer.from_config(config, camera_calibration=..., homography=...) reads the 300×300 mm bed and calibration.enabled. Calibration is disabled by default; disabled results remain in pixels. When enabled, transform_workpiece returns a transformed center, every contour vertex, machine direction vector/angle, and a ValidationResult. Out-of-bed geometry is reported without clamping. The current project has no measured camera or bed calibration files, so machine coordinates should remain disabled until those measurements are supplied.

Run module and integration tests from this directory with:

    # Existing project environment (per AGENTS.md)
    ..\.venv\Scripts\python.exe -m unittest discover -s tests -v

    # Or the V1-local environment created by the setup steps above
    .venv\Scripts\python.exe -m unittest discover -s tests -v

Homography files include their source pixel space and, when supplied, source image size. Transforms reject a size mismatch rather than applying camera parameters to a different resolution. The calibration unit tests use known control-point correspondences and a known radial-distortion point. They test mathematical mapping and software behavior; they do not certify physical machine accuracy.

After collecting real calibration measurements, load them and enable the transform like this:

    from calibration import CameraCalibration, CoordinateTransformer, HomographyCalibration
    from config.loader import load_config

    camera = CameraCalibration.load("calibration/camera.json")
    homography = HomographyCalibration.load("calibration/homography.json")
    config = load_config()
    config["calibration"]["enabled"] = True
    config["calibration"]["homography_pixel_space"] = homography.pixel_space
    transformer = CoordinateTransformer.from_config(
        config, camera_calibration=camera, homography=homography
    )
    machine_pose = transformer.transform_workpiece(workpiece, image_size=(width, height))

With calibration disabled, the same transform returns the original pixel geometry and marks units as px. Do not set calibration.enabled until both files are based on measured data and the homography residuals are reviewed.


## Workpiece geometry

The geometry/ package builds Shapely polygons in machine millimeters from each Workpiece contour. It requires an enabled CoordinateTransformer; with calibration off, geometry processing fails rather than treating pixels as millimeters. Interior mask contours are retained as holes. If segmentation did not preserve a required hole, pass its measured contour explicitly; ring and tab safe regions fail closed when no hole contour is available.

config/app_config.yaml contains a separate geometry.safety_margin_mm value for vanh_khuyen, mo_bia, and hinh_chu_nhat. The checked-in values are 0.0 placeholders, not recommended physical clearances. Replace them with the measured/design-approved margins. forbidden_regions_mm accepts per-class polygons as lists of [x, y] machine-mm points.

For example, after loading measured calibration:

    from geometry.contour_builder import ContourBuilder
    from geometry.safe_region import SafeRegionBuilder
    from geometry.collision_checker import CollisionChecker

    geometry = ContourBuilder(transformer).build(workpiece)
    settings = config["geometry"]
    safe = SafeRegionBuilder.from_config(settings).build(geometry)
    collision = CollisionChecker().check(engraving_polygon_mm, safe)

For a Workspace overlay, call image_view.set_geometry_previews([safe], transformer). The preview draws the outer contour, inner contours, and tinted safe region over the camera image. The current reverse preview supports raw-pixel homographies; distortion-aware reverse projection is not implemented yet.

Run geometry tests with:

    ..\.venv\Scripts\python.exe -m unittest tests.test_geometry_processing -v

## Design processing

The Design Library in the left panel can create text outlines, import DXF/SVG/PNG/JPG, preview a selected design in Workspace, save it, and delete it. Saved manifests and raster sidecar files are stored under output/designs and restored when the application starts.

Text uses the selected TTF/OTF file and a size in millimetres. DXF modelspace imports LINE, ARC, CIRCLE, POLYLINE, LWPOLYLINE, and SPLINE; curves are flattened with a default maximum sagitta of 0.1 mm. DXF units come from $INSUNITS; unitless files require the explicit load_dxf(path, units="mm") API instead of a guessed scale.

SVG paths and basic line/polyline/polygon/rect/circle/ellipse shapes are converted to Shapely geometry. Root width/height and viewBox preserve the declared SVG physical ratio, CSS physical units are converted to mm, and SVG's downward Y axis is mapped to machine-style upward Y. Complex clipping, masks, filters, embedded images, and use references are not expanded by this loader.

PNG/JPG pixels remain in a RasterEngravingDesign with source bytes retained separately. If the file has no DPI metadata, the import dialog asks for its known physical width; height is calculated from pixel aspect ratio. The code does not assume a pixel-to-mm ratio. VectorEngravingDesign and RasterEngravingDesign are separate types. Vector scale/rotation/translation and non-destructive raster placement transforms are available from design.design_normalizer.

Programmatic example:

    from design.dxf_loader import load_dxf
    from design.design_normalizer import transform_vector_design

    design = load_dxf("part.dxf")  # uses DXF $INSUNITS
    moved = transform_vector_design(
        design, scale_x=1.2, rotation_deg=15, translation_xy_mm=(5, 10)
    )

## Auto-Fit

jobs.fit_engine.AutoFitEngine accepts an OK Workpiece, its matching SafeRegionResult, a vector design in mm, and UserSettings. The machine-mm workpiece center must be in origin_xy_mm, metadata["center_xy_mm"], or metadata["machine_pose"]["center_xy_mm"]; the pose angle can be supplied in metadata["machine_pose"]["angle_deg"] or UserSettings.workpiece_angle_deg. The current vision adapter stores image-pixel centers, so copy the calibrated CoordinateTransformer result into the machine-pose metadata before fitting. Missing or failed pose returns NO_VALID_PLACEMENT.

The relative design angle is added to the workpiece pose. CENTER_FIT fixes the design center to the workpiece center; USER_POSITION_FIT uses user_position_xy_mm; MAX_SIZE_FIT searches valid points in the safe region and selects the largest scale it finds. Scale search uses exact Shapely geometry checks and never clips an outside design. MAX_SIZE_FIT samples a bounded position grid (up to 41×41 candidates), so its best placement depends on position_step_mm and max_position_candidates.

fit_jobs accepts multiple EngravingJob items, a safe-region mapping keyed by Workpiece ID, and settings keyed by job ID. Jobs on the same Workpiece are fit in order; prior successful designs are reserved, with optional job_clearance_mm. The same VectorEngravingDesign object can be assigned to multiple Workpieces. A different design is assigned per job by supplying a different job.design.

    from jobs.fit_engine import AutoFitEngine, UserSettings

    engine = AutoFitEngine()
    result = engine.fit(
        workpiece, safe_region, vector_design,
        UserSettings(strategy="MAX_SIZE_FIT", relative_angle_deg=5.0),
    )
    if result.status.value == "NO_VALID_PLACEMENT":
        print(result.errors)

Fit scales are sampled from the theoretical bounding-box upper limit down to min_scale using scale_scan_steps; the highest feasible sampled interval is refined by binary search. Increasing scale_scan_steps can catch narrower feasible bands at additional compute cost. The final accepted result is always rechecked with exact geometry coverage and forbidden-area intersections.
