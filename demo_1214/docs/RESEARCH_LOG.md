# Research log

## Phase 1 — locked segmentation baseline
- **Question/input:** Can conventional background subtraction segment the known 2 mm circular plywood target? Fifteen R1 samples distributed over 25 labeled positions; 41.9125 mm diameter metadata.
- **Method/output:** `optimize_threshold.py` compares color pipelines; selected HSV background subtraction with S/V weights 0.7/0.3, blur=3, Otsu, morphology=3, scale=1.0. `evaluate_baseline.py` evaluates 125 captures and writes `ket_qua/01_baseline/`.
- **Evidence/conclusion:** `best_vision_config.json` records the 15/15 search result and MAE 0.11155 mm. The full saved 125-image baseline is the primary regression reference. Selection/search performance is not independent absolute-accuracy evidence.
- **Retained:** `optimize_threshold.py`, `best_vision_config.json`, `evaluate_baseline.py`, outputs and images. **Not advanced:** no nontraditional segmentation was adopted.

## Phase 1B — calibration target geometry correction
- **Question/input:** Does using measured internal ChArUco pitch change K? Nineteen calibration views, 1,026 corners; same observations and default detector.
- **Method/output:** nominal K0 reproduced and measured-pitch K1 via `run_phase1b_calibration.py`; report/CSV/NPZ under `ket_qua/01b_calibration_target_correction/`.
- **Quantitative:** stored/reproduced K0 RMS 0.3533343/0.3533341 px; K1 RMS 0.3534105 px. K0 and K1 have similar reprojection residuals; the difference in target pitch is a physical-scale hypothesis. Per-axis derived pitches 25.1775/24.9700 mm assume uniform axis scale and orthogonality.
- **Retained:** K0 is preserved; K1 is a research candidate. No certainty claim without target measurement uncertainty/flatness evidence.

## Phase 2 — H0 and ChArUco audit
- **Question/input:** Are H0 coordinate mappings, ChArUco spacing and pose internally consistent? Existing 10x7 target image and five manually declared H0 points.
- **Method/output:** `audit_homography.py` records H0, H1 multi-corner local-board candidate, H2 pose candidate, spacing, grouped validation and inverse projection under `ket_qua/02_homography_audit/`.
- **Conclusion:** Preserve original H0 and declared 299x300 mm. H1/H2 do not gain a verified machine origin merely by fitting the board. The fitted H0 residuals at click points are not independent accuracy evidence. Pose height from H is not the 435 mm housing measurement.

## Phase 2B — independent spatial validation
- **Question/input:** How do K/target geometry/H candidate variants compare on a held-out ChArUco image and the 125 workpiece captures?
- **Method/output:** `run_phase2b_validation.py`, `run_phase2b_workpieces.py`, and `analyze_phase2b_statistics.py`; 54 validation corners, grouped/held-out geometry diagnostics, paired workpiece comparisons, and fixed position split. Outputs under `ket_qua/02b_geometry_validation/` and `ket_qua/02b_workpiece_evaluation/`.
- **Quantitative:** D/H2 independent rigid-shape RMSE 0.1868437 mm after SE(2) rigid alignment. This is shape consistency, not absolute machine-coordinate error. Geometry-isolation M0 diameter MAE: H0 0.1105955, A/H2 0.0655406, D/H1 0.0995400, D/H2 0.1252665 mm. End-to-end M0 diameter MAE: H0 0.1105955, A/H2 0.0655402, D/H1 0.0984256, D/H2 0.1242920 mm. Thus the user-supplied 0.0984/0.1243 are consistent with end-to-end; geometry-isolation results are distinct and must not be blended.
- **Retained:** H0 baseline; D/H2 primary geometry research candidate; D/H1 comparison; A/H2 diameter comparison only. No fixed position correction.

## Phase 3 — contour boundary refinement
- **Question/input:** Can local subpixel refiners select a more accurate top-surface boundary while holding baseline segmentation fixed? 125 annular workpiece images plus synthetic supersampled shapes/profiles.
- **Method/output:** `run_phase3_boundary.py`, `vision/boundary/refine.py`, `run_phase3_synthetic.py`, `analyze_phase3_statistics.py`; outputs under `ket_qua/03_boundary_refinement/`.
- **Quantitative:** On D/H2 M0 MAE 0.1252665 mm; M1 sigma 0.5/0.8/1.0/1.2: 0.1752387/0.2426786/0.2845996/0.3217282; M2 0.2699420; M3A 0.3088678; M3B 0.3783282; M4 0.1896916; M5 0.3783051 mm. These are all-image diameter evaluation values; holdout values are in `method_comparison.csv`. Synthetic single-step average point error is not physical camera validation.
- **Conclusion/limits:** No tested refinement improved real-image diameter MAE. Multi-transition sidewall/shadow profiles are ambiguous. Source audit confirms M4's prior is computed on pre-resample points but indexed after resampling; M5 uses erf/confidence/MAD but no M4 prior. Mark M4/M5 results as affected by implementation questions. M0 saved rows are copied from Phase 2B; refined rows use contour transform/re-rasterization, so input equivalence also needs audit.
- **Retained:** M0 as reference; M1–M5 as research records only. No production switch.

## Phase 3B/4+
Not run. Phase 3B is implementation audit and is the next phase. Phase 4 must not start until the user authorizes it after review.
# Phase 3B — implementation audit and contour ablation (2026-12-14)

See `ket_qua/03b_boundary_audit/phase3b_final_report.md`. Re-ran the locked baseline on all 125 images into an isolated folder; it matched the saved Phase 2B P1 H0 rows exactly in diameter. Traced M4's prior-to-resampled-contour index mismatch and added M4R with geometric prior evaluation at the exact resampled sample coordinates. M4R fixes correspondence but increases D/H2 MAE versus float M0 from 0.1253 to 0.2097 mm; M5R MAE is 0.2445 mm. Both remain research-only.

The float/round/raster/resample ablation found small input representation changes (rounding paired MAE delta +0.0015 mm; M3B float vs original diameter MAE differs ~0.0002 mm), while M3B retains -0.3785 mm bias. Pixel-cell synthetic testing validates integer pixel centers and half-pixel cell extent for an area-integrated straight edge; broader optics/material simulation and Lab-profile study remain needed to explain the real-image edge shift. No calibration, H, raw data, Phase 1–3 outputs, baseline, or production configuration was changed.

Added a controlled supersampled/pixel-area synthetic profile audit: six straight/rotated/curved geometries, ten subpixel phases, ideal area coverage, 0.8 px Gaussian blur, contrast inversion and low contrast, plus simple sidewall/shadow step profiles. Ideal-profile M3B center error remains within 0.10 px; simple sidewall/shadow examples shift +0.60/+0.05 px, not in the observed negative direction. This rules out only the tested idealized convention/blur/contrast cases and does not explain the real image bias.

# 2026-12-15 — Phase 4A multi-instance extraction

Implemented a research pipeline around frozen M0: background-reference foreground extraction, connected components (8-foreground/4-background), RETR_TREE topology, original-mask retention, contour/area descriptors, H0 nominal coordinate export, quality flags, diagnostics and CLI. Synthetic topology tests passed. The 125-image M0 mask equality check passed exactly; the extraction reported extra small components and flags. No accuracy was inferred because no instance ground truth exists. Additional 45 image files were inventoried; filenames were not treated as labels. See `ket_qua/04a_instance_extraction/phase4a_final_report.md` and ISSUE-015–017.

