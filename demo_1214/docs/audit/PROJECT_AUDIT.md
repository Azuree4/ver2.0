# Project file and dependency audit

Audit scope: `demo_1214` only, as of 2026-12-14. The enclosing repository contains separate legacy/demonstration folders and is not consolidated here. Pre-cleanup checksum inventory: `../audit/pre_cleanup_sha256.csv` (666 non-cache paths, 665 readable, one unreadable Excel lock; 395,950,460 bytes). After adding docs and two isolated regression output sets and removing 15 `.pyc` files/three cache directories, but before adding the consolidation ZIP: 982 files, 473,925,223 bytes, zero `.pyc`/`__pycache__` under this subtree. The final bundle adds one file and includes its documents/source/evidence. One Excel lock remains unhashable. Classification is for a file or explicit path group, not a claim that every generated file is an input to production.

## Source and entry-point inventory

| File/group | Class | Purpose / phase | Dependencies / evidence | Recommended action / risk if removed |
|---|---|---|---|---|
| `optimize_threshold.py` | ACTIVE | Shared baseline image preparation, segmentation, contour/fitting and 15-position parameter search; Phase 1 | OpenCV, NumPy; imported by baseline, Phase 2B, Phase 3; README CLI | Keep; removing breaks principal pipeline and reproductions |
| `evaluate_baseline.py` | ACTIVE/GENERATED-CLI | Full 125-image M0 evaluation/report generation | Imports `optimize_threshold`; directly calls via CLI; new isolated `--output-dir` option | Keep; default writes protected `ket_qua/01_baseline`, so regression must pass explicit output dir |
| `pixel_to_machine.py` | ACTIVE/REFERENCE | Forward/inverse raw-image to declared machine coordinates | OpenCV, NumPy, root K/D and H JSON; direct import in Phase 1B/2B tests | Keep; frame semantics are documented/tested; removal risks double undistortion or changed mapping |
| `camera_calibration_KD_reference.json` | REFERENCE/PROTECTED | Stored K0,D0 calibration | Loaded by several scripts/config; no safe replacement selected | Keep immutable; removal disables mapping/calibration reproduction |
| `homography_machine.json` | REFERENCE/PROTECTED | Original five-point H0 and declared machine coordinates | Loaded by optimizer/converter/evaluators; source for Phase 2 H0 | Keep immutable; removal loses current machine-frame baseline |
| `best_vision_config.json` | ACTIVE/PROTECTED | Locked M0 segmentation parameters | Loaded by baseline/Phase 2/3; explicitly documented | Keep; changes alter all measurements |
| `homography_charuco.py` | RESEARCH/REFERENCE | Interactive/manual H acquisition utility | OpenCV GUI, K/D, target files; separate CLI workflow | Keep; not duplicate of offline audit; deleting removes H acquisition path |
| `audit_homography.py` | RESEARCH | Phase 2 ChArUco/H0/H1/H2/pose/inverse audit | Imports optimizer helpers; reads board/config/data; direct CLI | Keep as independent experiment record; does not automatically run in active pipeline |
| `run_phase1b_calibration.py` | RESEARCH | Nominal vs measured target calibration; Phase 1B | OpenCV, NumPy, calibration image folder, measured config | Keep; reproduce with `ket_qua/01b...`; removal loses measurement-derived K1 evidence |
| `run_phase2b_validation.py` | RESEARCH | ChArUco candidate and held-out geometry validation | OpenCV, NumPy, Phase 1B outputs, two board images | Keep; outputs are not machine registration |
| `run_phase2b_workpieces.py` | RESEARCH | Geometry-isolation/end-to-end 125-image comparison | Imports optimizer and pose; Phase 2B models, baseline, raw captures | Keep; preserve negative and comparative findings |
| `analyze_phase2b_statistics.py` | RESEARCH/GENERATED-CLI | Phase 2B summary/bootstrap/regression | NumPy, Matplotlib; reads Phase 2B CSVs | Keep; not auto-imported by main detector |
| `vision/boundary/refine.py` | RESEARCH | Float contour resampling, local profile M2–M5 | OpenCV, NumPy; imported only by Phase 3 scripts/tests | Keep research-only; remove from active detector imports only after future architecture review |
| `run_phase3_boundary.py` | RESEARCH | M0–M5 and geometry interactions on 125 real images | Optimizer, H/pose, Phase 2 outputs, raw images, Phase 3 config | Keep; M4/M5 are under implementation audit |
| `run_phase3_synthetic.py` | RESEARCH | Supersampled shapes and multistep profile test | Refinement module, OpenCV, NumPy, Matplotlib | Keep; results do not validate physical top edge |
| `analyze_phase3_statistics.py` | RESEARCH/GENERATED-CLI | Phase 3 metrics, grouped bootstrap, spatial summaries/figures | CSV outputs, NumPy, OpenCV, Matplotlib | Keep; standalone research analysis, not active runtime |
| `test_phase1b2b.py`, `test_phase3_boundary.py` | ACTIVE-QUALITY | Transform, geometry and contour regression/unit tests | unittest, OpenCV, NumPy; explicit CLI in docs | Keep; protects frame and implementation behavior |
| `configs/phase3_boundary.json` | RESEARCH/CONFIG | Frozen Phase 3 candidate params/split policy | Loaded by Phase 3 runner/synthetic tool | Keep immutable with outputs; do not promote into production config |
| `.npz`, `camera_poses/`, `homographies/`, measured-board JSON | REFERENCE/GENERATED | Reproducibility inputs/candidates from calibration and pose phases | Explicit paths in Phase 2B/3 scripts | Keep; removal prevents model reproduction |

## Data and result groups

| File/group | Class | Purpose / evidence | Action / removal risk |
|---|---|---|---|
| `phoi_tron/raw/**` (125 workpiece captures + `nen.jpg`) | REFERENCE/PROTECTED | Explicitly enumerated by evaluator, Phase 2B and Phase 3; source dataset | Never delete or relocate in this cleanup |
| `phoi_tron/notes/**` | REFERENCE/PROTECTED | Position, repeat and diameter metadata | Preserve; needed for splits/evaluation context |
| `charuco_z0/**` | REFERENCE/PROTECTED | Phase 2/2B board inputs | Preserve; source for calibration/geometry evidence |
| `backup/**`, `anh_phoi/**`, `anh_chat tong hop/**` | REFERENCE/UNKNOWN | Historical/user images; not established as disposable by static import | Preserve pending per-file provenance review |
| `ket_qua/01_baseline/**` | GENERATED/PROTECTED BASELINE | Saved 125-image baseline, split manifest and workbook | Never overwrite for regression; preserve all contents |
| `ket_qua/01b_calibration_target_correction/**` | GENERATED/RESEARCH | Phase 1B CSV/JSON/NPZ/report/diagnostics | Preserve; NPZ/CSV are scientific evidence |
| `ket_qua/02_homography_audit/**`, `02b_geometry_validation/**`, `02b_workpiece_evaluation/**` | GENERATED/RESEARCH | Phase 2/2B comparisons, pose/H candidates and metrics | Preserve; do not conflate frame/estimand |
| `ket_qua/03_boundary_refinement/**` | GENERATED/RESEARCH | Phase 3 outputs, overlays, profiles, synthetic results and report | Preserve; M4/M5 outputs flagged as implementation-limited |
| `optimization_results.csv`, `debug_comparison.png` | GENERATED/REFERENCE | Phase 1 search result/diagnostic | Preserve, needed to explain locked M0 selection |
| `phase*_bundle.zip` | ARCHIVED/GENERATED | Existing reproducibility bundles | Preserve; not source-of-truth for editable code |
| `~$results_baseline.xlsx` | TEMPORARY/UNKNOWN | Excel lock name; read denied while likely open | Left untouched; determine after workbook closes |
| `__pycache__/**`, `*.pyc` | TEMPORARY/GENERATED | Python import/test cache | Safe to remove after tests; source/output unaffected |

## Duplicate/legacy assessment

No source files were merged or moved. `homography_charuco.py` is an interactive acquisition CLI; `audit_homography.py` is an offline multi-model audit, so similar H-related naming does not make them duplicates. `optimize_threshold.py` contains shared detector helpers, while `evaluate_baseline.py` is the full dataset driver. The two phase analyzers handle different result schemas and estimands. Circle-fitting/pose helpers have overlapping concepts but distinct coordinate assumptions; consolidating them without behavioral tests could change mm values. Unused-in-import does not imply deprecated: each research runner has an explicit CLI and output evidence.

## Dependency and path audit

- Runtime imports found: Python standard library, OpenCV (`cv2` 5.0.0), NumPy 2.5.4; Matplotlib 3.11.2 is needed by standalone analysis/Phase 3 diagnostics. No YOLO import exists in the `demo_1214` production path. Dependency versions are captured in regression report.
- Dynamic loading: no `importlib`, `exec`-based loader or plugin loader found in project Python source. JSON/NPZ and paths are dynamically read through `Path`/`json`/`numpy.load`; those explicit references were inspected.
- Entrypoints are guarded by `if __name__ == '__main__'`; research is not imported by `optimize_threshold.py` except where a research CLI explicitly imports its helpers.
- Hardcoded roots are `Path(__file__).resolve().parent`; data/results paths are mostly phase-relative. The main baseline's output default targets the protected baseline, so its new CLI flag allows explicit safe regression output. Other phase scripts still target their established result folders; snapshot outputs before rerunning.

## Cleanup outcome

Only documentation and a backward-compatible output-directory option were added. No source/results/calibration/H/raw dataset was migrated, merged, archived or deleted. Caches are reported separately and removed after verification. This minimal-change choice preserves the 16 existing Python source files and path-dependent experiments; wider restructuring should wait until isolated regression and Phase 3B implementation audit are complete.
