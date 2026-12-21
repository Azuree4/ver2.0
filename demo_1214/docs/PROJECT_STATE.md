# Project state

Updated 2026-12-15. This record describes verified artifacts under `demo_1214`; named measurements remain nominal or provisional where called out.

## Goal and scope
**Thesis:** traditional image processing for recognizing, locating, and simulating engraving alignment on multiple flat workpieces. No YOLO in the principal pipeline, no CAD/DXF boundary mapping, and no real engraver control in current scope. Intended future pieces: `vanh_khuyen`, `hinh_chu_nhat`, `mo_bia`; the current 125-image circular plywood evaluation set does not provide examples for the other shapes or annular-hole recovery.

## Hardware and coordinate assumptions
- Ugreen CM678 camera, 1920x1080; fixed above the bed. Approx. 435 mm is measured from camera housing to bed, not calibrated optical-center height.
- Workspace declaration remains X=299 mm, Y=300 mm; measured machine limits/uncertainty have not been supplied. Bed plane is nominal Z=0; workpiece top height nominal 2 mm.
- Machine +X points right and +Y points away/up as marked. Pixel u grows right, v down. Camera pose depends on the declared world axes. No verified board-to-machine registration exists for D/H1 or D/H2.
- Stored K0 and Phase 1B measured-board K1 are separate candidates. K0: fx=1135.2175, fy=1124.0212, cx=976.3462, cy=539.3230, RMS=0.353334 px. K1: fx=1131.0121, fy=1129.2106, cx=975.7474, cy=539.2982, RMS=0.353410 px. Do not conflate these fit residuals with absolute accuracy.
- ChArUco configuration: 10x7 squares, nominal 25 mm square, nominal 18 mm marker, DICT_4X4_50. Measured internal spans imply 25.1775 mm X pitch and 24.9700 mm Y pitch, under per-axis uniform scale and orthogonality assumptions. Caliper uncertainty is unknown.

## Active reference and research candidates
- Existing principal measurement baseline: M0 segmentation/contour and circle fit from locked `best_vision_config.json`; H0 maps undistorted K-pixel coordinates to declared machine mm.
- H0, M0 and the saved Phase 1 125-image results are protected comparisons. Do not silently replace them.
- D/H2 is the main research geometry candidate, D/H1 a geometry comparator, and A/H2 a diameter-evaluation comparator; none has independently verified machine registration. A lower diameter MAE alone does not validate a homography.
- M1 Gaussian, M2 gradient, M3A quadratic, M3B erf, M4 geometry-prior, M5 confidence/MAD are experimental only. Phase 3 found no real-image diameter MAE improvement over M0. M4/M5 require implementation audit before efficacy claims.

### Phase 3B status (2026-12-14)
- Isolated audit: `ket_qua/03b_boundary_audit/`. Direct `evaluate_baseline.py` reproduction processed 125/125 captures and matched the saved Phase 2B `P1_H0_baseline_saved` diameters exactly for all 125; it differs from the H0 candidate by at most 0.000107 mm due to its separate evaluation transform path.
- Confirmed ISSUE-004: old M4 calculates prior offsets before resampling (305–307 prior points versus 238–239 refined samples in representative images), then indexes them together. New M4R computes prior at each resampled point and asserts equal correspondence. The fix passes automated pointwise recomputation tests.
- Controlled D/H2 ablation shows rounding adds about 0.0015 mm paired MAE; float versus re-rasterized contour changes are small. M3B float and M3B original differ by about 0.0002 mm MAE, so re-rasterization does not explain its roughly -0.38 mm diameter bias.
- M4R MAE is 0.2097 mm vs M0F 0.1253 mm; M5R is 0.2445 mm. Neither is selected. Keep M0 as Phase 4 comparator; no production switch, H/calibration changes, or Phase 4 implementation occurred.
- Absolute machine accuracy and true top-surface edge remain unverified; D/H2 is still not registered to the machine origin. Synthetic convention checks are partial, not evidence of physical edge truth.

## Data and results
- 125 circular plywood captures, 25 positions, five repeats each; the inspected raw samples are solid disks and the Phase 4A M0 masks contain no detected holes, so this set does not validate annular-hole recovery. Reference diameter 41.9125 mm comes from caliper metadata; measurement uncertainty is unavailable. Preserve split: 15 development captures, 60 repeat-seen captures, 50 unseen-position holdout.
- Phase 2B independent ChArUco validation has 54 corners, but is spatially limited and cannot register board origin to machine origin.
- Phase 2B independent rigid-shape RMSE for D/H2 is 0.18684 mm (SE(2)-aligned shape comparison, not absolute machine accuracy). Phase 2B geometry-isolation M0 diameter MAE: H0 0.11060, A/H2 0.06554, D/H1 0.09954, D/H2 0.12527 mm. End-to-end M0 MAE: H0 0.11060, A/H2 0.06554, D/H1 0.09843, D/H2 0.12429 mm. The user-provided 0.0984/0.1243 values refer to end-to-end; geometry-isolation values differ and must not be interchanged.
- Phase 3 D/H2 M0: MAE 0.12527 mm, pooled within-position SD 0.02183 mm. M1 sigma 0.5/0.8/1.0/1.2 MAE 0.17524/0.24268/0.28460/0.32173 mm; M2 0.26994; M3A 0.30887; M3B 0.37833; M4 0.18969; M5 0.37831 mm. Refinement did not improve diameter accuracy. M4 is affected by a verified correspondence defect and is diagnostic only.
- D/H2 M0 position-mean residual has X slope +0.000807 mm/mm (R²=0.608), Y slope -0.000148 (R²=0.023), using fixed H0 machine coordinates only as a spatial index. This suggests position dependence, not a uniquely identified cause.

### Phase 4A status (2026-12-15)
- Implemented M0 foreground extraction, 8-connected component instances with 4-connected background convention, per-component `RETR_TREE` topology, descriptors, frame-local IDs, diagnostic flags, JSON/CSV export, overlays, and CLI in `vision/` and `run_phase4a_instances.py`.
- M0 remains an exact reference comparator; its frozen 3 px open/close morphology is preserved. A separate no-morphology run records topology effects. Baseline source/configuration/results are untouched.
- Synthetic binary-mask tests cover solid, annular, concave, nested, multiple-hole, near-touching, clipped, rotated, mixed-size, connectivity, morphology merge, and noise cases. Results are in `ket_qua/04a_instance_extraction/phase4a_final_report.md`.
- The 125-image run compares generated masks directly with the frozen M0 helper, then extracts every component. Tiny regions are retained and flagged; component counts are not accuracy metrics without annotations. The 45 additional `anh_phoi/` images are inventoried without inferred ground truth; all 45 decode through the byte-based loader.
- H0 coordinates are nominal declared machine coordinates. D/H2 remains unregistered. Phase 4A does not classify, track, estimate final pose, modify calibration, or replace production settings.

## Next
Collect labeled multi-workpiece images and validate Phase 4A candidate counts, masks, and topology against annotations before Phase 4B classification. Document acquisition conditions and add instance annotations for `anh_phoi/`. Obtain independent machine registration and edge/size standards before claiming absolute accuracy or changing H0.

See `RESEARCH_LOG.md`, `DECISION_LOG.md`, `EXPERIMENT_REGISTRY.md`, `COORDINATE_SYSTEMS.md`, `ERROR_BUDGET.md`, `KNOWN_ISSUES.md`, `ROADMAP.md`, and `REPRODUCIBILITY.md`.
