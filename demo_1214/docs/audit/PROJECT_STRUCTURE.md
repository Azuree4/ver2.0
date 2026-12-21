# Project structure

The existing `demo_1214` layout is deliberately retained because scripts resolve phase data/config paths relative to their own directory. The audit creates documentation under `docs/` without migrating datasets or result folders.

```text
demo_1214/
  AGENTS.md                         persistent project instructions
  README.md                         human entry point and phase commands
  optimize_threshold.py             locked segmentation search / shared detector helpers
  evaluate_baseline.py               full baseline evaluation CLI
  pixel_to_machine.py                raw-pixel <-> declared machine transform
  camera_calibration_KD_reference.json, homography_machine.json
  best_vision_config.json            locked M0 config
  run_phase1b_calibration.py         research calibration experiment
  audit_homography.py                Phase 2 candidate/pose audit
  run_phase2b_*.py                   validation/evaluation experiments
  run_phase3_*.py, analyze_phase*.py Phase research/evaluation CLI
  vision/boundary/refine.py          research-only M2-M5 implementations
  configs/phase3_boundary.json       frozen Phase 3 research parameters
  phoi_tron/, charuco_z0/             protected raw data and notes
  ket_qua/01_baseline/                protected baseline
  ket_qua/01b*,02*,02b*,03*            phase evidence and generated outputs
  docs/                              durable state, audit, decisions and handoff
```

The enclosing repository also contains other demos/legacy projects. They are outside this cleanup's scope. Within `demo_1214`, no source/output move or deletion is justified yet because standalone entry points and relative-path dependencies are active. See `audit/PROJECT_AUDIT.md` and `audit/FILE_MIGRATION_MAP.csv`.
