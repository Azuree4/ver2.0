# Cleanup and consolidation report

Date: 2026-12-14. Scope is the `demo_1214` subtree. The enclosing workspace includes unrelated YOLO/demo/legacy folders; they were not modified. No Phase 4 algorithm was implemented.

## Before and after structure

Before: flat project root with 17 Python files, JSON/config files, phase input folders and `ket_qua/` evidence; no project-local AGENTS or durable docs. After: existing code/data/results paths remain in place; a project-local `AGENTS.md`, indexed README and `docs/` knowledge/audit records have been added. This small change keeps `Path(__file__)`-relative CLIs and older result paths valid.

The pre-change checksum inventory lists 666 non-cache paths and 395,950,460 bytes; 665 were readable and one Excel lock item was inaccessible. The snapshot intentionally excluded `__pycache__`, so it does not include the 15 `.pyc` files later removed (their size was not separately recorded). After docs, isolated before/after 125-image regression outputs and tests, and before creating the consolidation ZIP, `demo_1214` contained 982 files and 473,925,223 bytes. Fifteen `.pyc` files and three `__pycache__` directories were removed; all datasets, calibration/H files, baseline/research CSV/JSON/NPZ/reports/diagnostic evidence and existing ZIP bundles remain. The lock file remains unreadable and untouched. The final tree contains 983 files including the consolidation bundle.

## Retained and logically separated modules

- **Active reference path:** `optimize_threshold.py` provides shared preprocessing/segmentation/fitting helpers and the locked M0 behavior; `evaluate_baseline.py` evaluates the 125 images; `pixel_to_machine.py` defines raw-pixel and machine-coordinate transforms.
- **Research CLIs:** calibration, homography/pose, Phase 2B, Phase 3 and statistical scripts remain explicit standalone entry points. They are not automatically invoked by the active detector. M1–M5 implementations are imported only by Phase 3/test code.
- **Protected data/evidence:** `phoi_tron`, `charuco_z0`, `backup`, K/D, H0, M0 config and all existing `ket_qua` phase folders remain at their original paths.

## Merges, archive, removals

- No code files were merged: similar names were not enough to prove equivalent frames, units, behavior or purpose.
- No source, report, result, image, or configuration was moved into an archive or deleted.
- Confirmed `__pycache__`/`.pyc` files are the only cleanup candidates removed after tests; they are regenerable. The Excel lock `~$results_baseline.xlsx` is inaccessible and may belong to an open workbook, so it remains untouched.
- Research algorithms not promoted: M1 Gaussian variants (worse MAE in tested range); M2/M3A/M3B/M4/M5 (none improved real-image diameter MAE). M4/M5 are additionally flagged for implementation defects; their stored outputs are preserved but not treated as final efficacy evidence.

## Configuration consolidation

The current authoritative sources remain separate: K/D JSON, H0 JSON, M0 `best_vision_config.json`, Phase 3 research config and Phase 2B split/result tables. No single executable config registry was introduced because moving constants could change prior arithmetic and require broader refactoring. The audit lists duplicate hardcodes and sources; future consolidation must pass isolated regression first. Reference diameter is kept evaluation-only.

## Regression result

The 125-image baseline ran both before and after adding explicit output-directory support into isolated folders. Both runs matched the saved 125-row baseline exactly on success, split, diameter, error and center; max difference 0.0; 125/125 success, 0 missing. Bias +0.05891175 mm; MAE 0.11059581 mm; RMSE 0.14136266 mm; pooled within-position SD 0.02314186 mm. See `REGRESSION_REPORT.md` and `REGRESSION_COMPARISON.csv`. Twenty tests passed. This verifies the CLI change, not absolute accuracy or the full physical system.

The curated `ket_qua/project_consolidation_bundle.zip` contains all new docs, code/configuration, test logs, regression summaries and selected phase CSV/JSON/NPZ/report evidence. It excludes raw image files, diagnostic PNGs, prior ZIP archives and the `backup/` tree.

## Remaining risks

Machine-frame registration, calibration/target uncertainty and absolute center/orientation truth remain unavailable. M4's offset/contour correspondence is wrong after resampling, and M5 does not integrate M4. Pixel center and contour rasterization equivalence require Phase 3B. The validation ChArUco image does not cover the far left/right edge of the declared workspace. See `../KNOWN_ISSUES.md`.
