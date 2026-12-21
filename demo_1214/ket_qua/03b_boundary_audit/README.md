# Phase 3B audit bundle

This directory contains isolated research outputs. Baseline, calibration, homographies, raw images and prior results were preserved.

Reproduce from the project root:

```powershell
.\.venv\Scripts\python.exe demo_1214\run_phase3b_audit.py
.\.venv\Scripts\python.exe -m unittest demo_1214.test_phase1b2b demo_1214.test_phase3_boundary demo_1214.test_phase3b -v
```

The audit script expects the project raw images and frozen Phase 1/2 inputs. The zip omits raw data. M0 remains the Phase 4 comparator; no method in this report is a production switch.
