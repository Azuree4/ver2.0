# Experiment registry

Metrics are reported by their own estimand and must not be pooled across geometry isolation, end-to-end, synthetic point localization, training residual, rigid-shape alignment, and absolute accuracy. Diameter error uses 41.9125 mm metadata only for evaluation. Full split tables and per-image values remain in linked CSVs.

## Phase 4A — instance extraction (2026-12-15)

Frozen M0 mask equivalence was checked on all 125 captures; the Phase 4A mask was pixel-identical on 125/125. Connected-components yielded 167 retained regions: 86 images with one, 36 with two, and 3 with three. 31 regions were provisionally flagged below 16 px²; flags do not remove instances. No single-workpiece GT masks/count labels exist, so these counts do not estimate accuracy. Binary-mask topology suite: 18/18 passed. Additional `anh_phoi/` inventory: 45 files recorded without class/count labels. Runtime and per-image metrics: `ket_qua/04a_instance_extraction/`.

## EXP-2C-01 — A/H2 single-corner board-to-machine extrapolation (2026-12-21)

Anchor the visually selected white-sheet lower-left corner `(589,920)` raw px to machine O; assume board +X parallel machine +X and flip board +Y to machine -Y. A/H2 maps the anchor to `(-20.6861,193.3289)` board-local mm. The candidate differs from H0 centers by mean 3.409 mm / P95 5.159 mm over 125 images and has 3.047 mm mean residual against five manual H0 landmarks. A/H2 diameter MAE remains .06554 mm because the frame change is rigid. The anchor is approximate, outside the ChArUco support region, and one point cannot verify rotation or scale. Research output only: `ket_qua/02c_AH2_paper_corner_anchor/`; do not promote to production machine homography.

| ID | Method/model | Dataset / metric | Result summary | Status | Evidence / reconsideration |
|---|---|---|---|---|---|
| P1-K0 | Stored/reproduced K0 | 19 calibration images / reprojection | RMS 0.3533343 / 0.3533341 px | Reference | `01b.../calibration_comparison.csv`; revisit with new calibration evidence |
| P1B-K1 | Measured-pitch K1 | Same 19 images / reprojection | RMS 0.3534105 px; measured pitch hypothesis | Research | Same CSV/report; revisit with target uncertainty/flatness |
| H0 | Manual five-point homography | Current frame / click fit residual | Preserve original; training residual is not validation | Baseline | `02_homography_audit/H0_original.json`; new measured machine registration |
| H0r | H0 recomputed with K1 | Declared manual coordinates | Separate candidate, not H0 | Research | `02b_geometry_validation/homographies/H0_recomputed_K1.json` |
| A/H1 | K0 nominal, ChArUco fit | 54-corner held-out rigid shape | RMSE 0.61838 mm | Research | `02b_geometry_validation/geometry_comparison.csv` |
| A/H2 | K0 nominal, pose | 54-corner held-out rigid shape | 0.56477 mm; M0 diameter MAE 0.06554 mm | Reference comparison | Same CSV and `02b_workpiece_evaluation/model_comparison.csv`; not selected on diameter alone |
| B/H1 | K0 measured target, H1 | Rigid shape | RMSE 0.23932 mm | Research | Geometry comparison; target-scale assumptions |
| B/H2 | K0 measured target, H2 | Rigid shape | RMSE 2.37104 mm | Rejected for current condition | Geometry comparison; revisit only after pose/target audit |
| C/H1 | K1 nominal target, H1 | Rigid shape | RMSE 0.61911 mm | Research | Geometry comparison |
| C/H2 | K1 nominal target, H2 | Rigid shape | RMSE 1.80561 mm | Rejected for current condition | Geometry comparison |
| D/H1 | K1 measured target, H1 | Rigid shape / diameter isolation | 0.24038 mm / MAE 0.09954 mm | Research comparator | Geometry comparison and model comparison |
| D/H2 | K1 measured target, pose | Rigid shape / diameter isolation | 0.18684 mm / MAE 0.12527 mm | Primary geometry candidate, provisional | Registration and X trend unresolved |
| H0/A_H2/D_H1/D_H2 end-to-end | Recomputed image geometry + same M0 segmentation | 125 captures / end-to-end diameter | MAE 0.11060/0.06554/0.09843/0.12429 mm | Evaluation comparison | `02b_workpiece_evaluation/model_comparison.csv`; do not mix with geometry isolation |
| K0-M0 | HSV background subtraction, contour/circle fit | 125 real captures | Frozen baseline; consult saved per-image and split tables | Reference | `01_baseline/`, `02b_workpiece_evaluation/` |
| M1 σ=.5/.8/1/1.2 | Gaussian input blur | 125 real captures, D/H2 geometry isolation | MAE 0.17524/.24268/.28460/.32173 mm | Rejected for current condition | Phase 3 tables; reconsider only with new imaging condition |
| M2 | Normal gradient peak | Real + synthetic | Real MAE 0.26994 mm; synthetic single-step often improves point error | Research/negative real result | Phase 3 outputs; requires labeled top boundary |
| M3A | Quadratic gradient peak | Real + synthetic | Real MAE 0.30887 mm | Research/negative real result | Same |
| M3B | Erf profile fit | Real + synthetic | Real MAE 0.37833 mm; systematic bias | Research/negative real result | Audit profile/edge correspondence; no fixed-offset correction |
| M4 | Candidate scoring with geometric prior | Real + synthetic | Recorded MAE 0.18969 mm; input correspondence bug confirmed | Invalid as efficacy estimate pending fix | Phase 3B must rerun in isolated output |
| M5 | Confidence/MAD filter | Real + synthetic | Recorded MAE 0.37831 mm; no M4 prior in implementation | Invalid as intended M4+M5 combination | Phase 3B audit/re-run |

End-to-end metrics live in `ket_qua/02b_workpiece_evaluation/model_comparison.csv`; they are separate from geometry-isolation and Phase 3 comparison. Holdout split, repeatability and runtime details are in phase-specific CSVs. No method is approved for active use based on a single metric.
# EXP-3B-01 — M4 correspondence and contour input ablation (2026-12-14)

- Frozen geometry: D/H2; frozen masks/config/split; 125 captures, 15 development / 60 repeated development positions / 50 unseen-position holdout.
- Branches: M0F, M0R, M0Raster, M0S, M0RS, M3B original/float, M4 original, M4R, M5R. Same seeded circle fit and fixed thickness transform.
- Main result: M4 correspondence defect confirmed and fixed in M4R; M4R MAE 0.2097 mm, M5R 0.2445 mm, M0F 0.1253 mm. Do not promote. Rounding and raster representation effects are small compared with boundary-refinement shift.
- Bootstrap: paired position-cluster, 2,000 replicates, seed 20261214. Dataset split unchanged. Full per-image outputs, configs, tests and figures in `ket_qua/03b_boundary_audit/`.
- Limitations: no machine-origin registration for D/H2, no physical top-edge ground truth, no Lab profile validation, synthetic convention suite partial.

