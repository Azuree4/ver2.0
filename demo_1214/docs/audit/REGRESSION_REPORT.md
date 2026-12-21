# Regression report — consolidation change

Date: 2026-12-14. The only measurement-source code change is an optional `--output-dir` argument in `evaluate_baseline.py`; default remains the existing `ket_qua/01_baseline` path. One full 125-image run with the pre-change code was written to `ket_qua/regression_20261214/01_baseline/` by redirecting its output variable in an isolated process. One full run with the CLI change used `--output-dir ket_qua/regression_20261214/after_cli/`. Neither run wrote to `ket_qua/01_baseline/`.

## Exact result comparison

| Metric | Saved baseline | Pre-change isolated | Post-change CLI isolated |
|---|---:|---:|---:|
| Images / complete dataset | 125 / 125 | 125 / 125 | 125 / 125 |
| Detection success | 125 | 125 | 125 |
| Failures / missing | 0 / 0 | 0 / 0 | 0 / 0 |
| Bias (mm) | +0.0589117481 | +0.0589117481 | +0.0589117481 |
| MAE (mm) | 0.1105958065 | 0.1105958065 | 0.1105958065 |
| RMSE (mm) | 0.1413626629 | 0.1413626629 | 0.1413626629 |
| Pooled within-position SD (mm) | 0.0231418579 | 0.0231418579 | 0.0231418579 |
| Frozen split counts | 15 / 60 / 50 | 15 / 60 / 50 | 15 / 60 / 50 |

All 125 filenames matched. Success flag, split, diameter, signed error and X/Y center coordinates matched exactly between pre-change and post-change, and between saved baseline and post-change; max absolute numeric difference for the compared metrology fields was 0.0. Per-split and per-position summaries matched. Runtime is intentionally excluded. The 15 development measurements also reproduced their `optimization_results.csv` references (15/15) in both runs.

## Protected artifact verification

SHA-256 values recorded before cleanup and checked after: K/D JSON, H0 JSON, locked M0 config, saved 125-row baseline CSV, split summary and 25-position summary were unchanged. H0/calibration/baseline data were not edited. The inventory is `pre_cleanup_sha256.csv`; a file lock `ket_qua/01_baseline/~$results_baseline.xlsx` could not be read and was left untouched.

## Software checks

- `python -m unittest demo_1214.test_phase1b2b demo_1214.test_phase3_boundary -v`: 20 tests passed.
- Import smoke check: 13 principal and research modules imported successfully.
- `evaluate_baseline.py --help` and `run_phase3_boundary.py --help` succeeded.
- Pixel/machine roundtrip, thickness plane and homography preservation are covered by tests.
- Runtime used Python 3.13, OpenCV 5.0.0, NumPy 2.5.4, Matplotlib 3.11.2. No standalone dependency lock/requirements file exists in `demo_1214`.

## Limits / status

Regression **passed** for the isolated baseline CLI change. This is not a claim that the whole measurement system is fully validated: it does not resolve machine registration, absolute ground truth, M4/M5 implementation defects, or field-wide geometry. The Phase 2/3 experiment generators were not rerun because their output folders contain protected research evidence; their recorded outputs were read and audited. Do not claim Phase 3B or Phase 4 validation.
