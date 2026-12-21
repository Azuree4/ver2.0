# Project guidance

## Project
`demo_1214` is the traditional-computer-vision research project for recognizing, locating, and simulating engraving alignment on flat, non-overlapping workpieces. Current phases establish camera/plane geometry and a single annular workpiece baseline; multi-workpiece recognition and engraving alignment are future work.

## Read first
For project tasks, read `docs/PROJECT_STATE.md`, `docs/DECISION_LOG.md`, `docs/KNOWN_ISSUES.md`, then the relevant phase report and `docs/REPRODUCIBILITY.md`.

## Entry points and layout
- Active baseline: `optimize_threshold.py`; full 125-image evaluation: `evaluate_baseline.py`.
- Calibration and research audits: `run_phase1b_calibration.py`, `audit_homography.py`, `run_phase2b_validation.py`, `run_phase2b_workpieces.py`, `run_phase3_boundary.py`, and `run_phase3_synthetic.py`.
- Machine coordinate conversion: `pixel_to_machine.py`.
- Boundary research module: `vision/boundary/refine.py`.
- Inputs/configuration: root JSON files, `configs/`, `phoi_tron/`, and `charuco_z0/`.
- Results: `ket_qua/`; persistent technical record: `docs/`.

## Invariants
- Preserve `homography_machine.json`, camera calibration, `best_vision_config.json`, raw photos, references, split manifests, and prior result folders. Do not change the declared 299 x 300 mm workspace without measurement evidence.
- Keep raw image pixels, K-undistorted pixels, camera, ChArUco-board, machine, and workpiece-local frames explicit. H consumes K-undistorted pixels; `pixel_to_machine()` accepts raw distorted pixels. Do not double-undistort or apply thickness twice.
- Workpiece top height is nominally 2 mm; use ray/plane geometry and parameterize it. The 435 mm housing measurement is not the optical center height.
- H0/M0 are research baselines. D/H2 and A/H2 are research/reference comparisons, not approved production replacements. M1–M5 remain research only; none replaces M0 in production.
- Never use the reference diameter to tune boundary localization or geometry. Keep the Phase 2B position split fixed and report development, repeat-seen, and unseen-position holdout separately.
- Preserve negative results and exact configs/output. Do not re-run old phases unless required; use isolated output directories and never overwrite protected baseline outputs.
- Do not remove files based only on missing imports. Check CLI entry points, paths, generated artifacts, and reproduction workflows first. Do not delete user data or unknown files.

## Checks and records
Run tests with `.venv\Scripts\python.exe -m unittest demo_1214.test_phase1b2b demo_1214.test_phase3_boundary -v`. Run an evaluation with an isolated `--output-dir`. On material changes, update `docs/PROJECT_STATE.md`, `docs/RESEARCH_LOG.md`, `docs/KNOWN_ISSUES.md`, `docs/ROADMAP.md`, and the decision/registry docs when warranted. See `docs/REPRODUCIBILITY.md`.

## Current status
Phase 1?3B research is recorded. Phase 4A instance extraction is implemented as a research pipeline; inspect `ket_qua/04a_instance_extraction/phase4a_final_report.md`. M0/H0 and calibration files remain protected. Phase 4B classification requires labeled multi-workpiece data and topology validation; absolute machine-coordinate claims still require verified registration. See `docs/KNOWN_ISSUES.md` for remaining limits.
