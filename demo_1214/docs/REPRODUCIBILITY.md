# Reproducibility

Run commands from repository root `D:\sch\DATN\ver2.0` in PowerShell. The project virtual environment is `.venv` at repository root; scripts live in `demo_1214`.

## Regression-safe baseline
The evaluator accepts an isolated output directory. Do not use the default `ket_qua/01_baseline` path for regression because it contains the protected saved baseline.

```powershell
.venv\Scripts\python.exe demo_1214\evaluate_baseline.py --output-dir demo_1214\ket_qua\regression_20261214\after
```

Compare `measurements_125.csv` and split summaries with the preserved `ket_qua/01_baseline/` artifacts; see `docs/audit/REGRESSION_REPORT.md`. Exact floating equality is expected within a fixed software/runtime environment; runtime fields are not a deterministic regression metric.

## Phase commands
```powershell
.venv\Scripts\python.exe demo_1214\run_phase1b_calibration.py
.venv\Scripts\python.exe demo_1214\audit_homography.py
.venv\Scripts\python.exe demo_1214\run_phase2b_validation.py
.venv\Scripts\python.exe demo_1214\run_phase2b_workpieces.py
.venv\Scripts\python.exe demo_1214\analyze_phase2b_statistics.py
.venv\Scripts\python.exe demo_1214\run_phase3_boundary.py
.venv\Scripts\python.exe demo_1214\run_phase3_synthetic.py
.venv\Scripts\python.exe demo_1214\analyze_phase3_statistics.py
.venv\Scripts\python.exe -m unittest demo_1214.test_phase1b2b demo_1214.test_phase3_boundary -v
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --regression-125 --output-dir demo_1214\ket_qua\04a_instance_extraction
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --input-dir demo_1214\anh_phoi --geometry-model none --output-dir demo_1214\ket_qua\04a_instance_extraction\dataset_inventory\additional_images
.venv\Scripts\python.exe -m unittest demo_1214.test_phase4a_instances -v
.venv\Scripts\python.exe demo_1214\build_phase4a_bundle.py --verify
```

Phase commands write to their phase result paths; preserve those outputs before rerunning. Do not rerun calibration/geometry phases without a technical reason or write into `01_baseline`. Phase 3's `--limit N` writes to an isolated smoke folder. Fixed seed is 20261214; libraries/platform can still affect results.

## Input provenance and safeguards
- Calibration observations: 19 views / 1,026 corners in `Anh_calib/`; raw target and workpiece images are protected.
- Workpiece data: `demo_1214/phoi_tron/raw/`; metadata and split manifest in notes/results.
- Locked baseline configuration: `demo_1214/best_vision_config.json`; calibration K,D: `camera_calibration_KD_reference.json`; machine H: `homography_machine.json`.
- Reference diameter is evaluation-only. Do not tune recognition/refinement or H against it.
- Before structure/code changes, check Git status and create/check `docs/audit/pre_cleanup_sha256.csv`; preserve unrelated/uncommitted files.
- No experiment should update production configuration/H implicitly. Every candidate gets a distinct filename and output directory.
