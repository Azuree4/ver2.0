# Phase 4A instance extraction

Research implementation for M0 foreground segmentation, frame-local connected components, contour topology, geometry descriptors and quality flags. It does not classify objects or produce a final pose.

## Requirements

Python 3.13, NumPy and OpenCV (the repository virtual environment provides these).

## Run from repository root in PowerShell

```powershell
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --image demo_1214\anh_phoi\MIX1.jpg --geometry-model none
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --input-dir demo_1214\anh_phoi --geometry-model none --output-dir demo_1214\ket_qua\04a_instance_extraction\new_images
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --regression-125 --output-dir demo_1214\ket_qua\04a_instance_extraction
.venv\Scripts\python.exe demo_1214\run_phase4a_instances.py --synthetic-only
.venv\Scripts\python.exe -m unittest demo_1214.test_phase4a_instances -v
```

Specify `--background`, `--config`, `--geometry-model H0|none`, and `--output-dir` as needed. `H0` writes nominal declared machine-frame measurements and is not an absolute accuracy claim. Output includes JSONL with local masks and contours, CSV summaries, foreground masks and optional overlays.

See `ket_qua/04a_instance_extraction/phase4a_final_report.md` for assumptions, evidence and known limitations. Instance annotations are required before reporting real-image precision/recall.
