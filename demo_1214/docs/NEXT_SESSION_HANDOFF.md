# Next-session handoff

## Goal/state
Project: traditional vision for locating flat non-overlapping pieces and later simulating engraving alignment. Phases 1?3B are recorded. Phase 4A instance extraction is implemented and evaluated in `ket_qua/04a_instance_extraction/`; review its report and metrics before continuing.

## Current reference
M0 segmentation/contour, locked `best_vision_config.json`; H0 remains machine-frame baseline, declared 299x300 mm; K0 stored calibration; nominal piece thickness 2 mm with ray-plane compensation. Keep H0/M0 immutable. D/H2 is a research candidate without verified board-to-machine origin. A/H2 is a diameter comparator only.

## Key results / don't repeat
- Phase 2B H0/A_H2/D_H1/D_H2 geometry-isolation M0 MAE: .11060/.06554/.09954/.12527 mm.
- D/H2 rigid shape RMSE .18684 mm is SE(2)-aligned relative geometry, not absolute machine accuracy.
- Phase 3 D/H2 M0 MAE .12527 mm; all boundary experiments raised MAE. M4 recorded metrics are suspect because prior samples are mis-corresponded after resampling; M5 does not include M4 prior. Don't promote either or apply fixed .48 px correction.
- Keep the 15 dev / 60 repeat-seen / 50 unseen-position split; never fit against holdout or nominal diameter.

## Open blockers
Read `docs/KNOWN_ISSUES.md` and `ket_qua/04a_instance_extraction/phase4a_final_report.md`. Annotate representative real multi-workpiece images (instance masks, holes, clipped status) and assess M0 fragments/noise before Phase 4B. Acquire independent machine registration and known standards before absolute machine-coordinate claims or changing H0.

## Read first
`AGENTS.md`, `docs/PROJECT_STATE.md`, `docs/DECISION_LOG.md`, `docs/KNOWN_ISSUES.md`, then `docs/ROADMAP.md`, relevant phase report, and `docs/REPRODUCIBILITY.md`.

## Commands
Tests: `.venv\Scripts\python.exe -m unittest demo_1214.test_phase1b2b demo_1214.test_phase3_boundary demo_1214.test_phase3b demo_1214.test_phase4a_instances -v`.
Baseline regression only to isolated output: `.venv\Scripts\python.exe demo_1214\evaluate_baseline.py --output-dir demo_1214\ket_qua\regression_<run-id>`.
Never run into `ket_qua/01_baseline` for regression. Phase 4B must wait for reviewed labeled multi-workpiece data; do not change H0/M0.
# Next session — Phase 3B findings

Read `ket_qua/03b_boundary_audit/phase3b_final_report.md` and `implementation_audit.md`. The exact baseline was rerun in an isolated output directory and matched saved Phase 2B `P1_H0_baseline_saved` diameters on all 125 images. M4's prior/sample index mismatch is confirmed; M4R fixes the correspondence but did not improve MAE. M0 remains the comparator. Do not alter calibration, homography, dimensions, baseline outputs, or production config.

Tests: `python -m unittest demo_1214.test_phase1b2b demo_1214.test_phase3_boundary demo_1214.test_phase3b -v` (26 passing in project and extracted bundle). Self-contained ZIP: `ket_qua/03b_boundary_audit/phase3b_boundary_audit_bundle.zip`; it includes the four required Phase 2B comparison PNGs and omits raw images. Before absolute machine-position claims, resolve machine registration / independent position ground truth as needed. If pursuing M3B edge localization, collect controlled top-surface, sidewall and shadow profiles; the current synthetic pixel-cell result is intentionally limited. Detailed logs are in `ket_qua/03b_boundary_audit/tests/`.

