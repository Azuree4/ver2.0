# Phase 3B — boundary implementation audit and error isolation

**Status:** core code audit, direct baseline reproduction, D/H2 input ablation and 125-image M4/M5 comparison complete. Comprehensive optical/material synthetic validation, Lab-profile study and physical top-edge ground truth remain incomplete. No Phase 4 code or production switch was made.

## Findings

1. **Confirmed defect:** old M4 calculates its geometric prior on the pre-resampled contour, then `refine()` creates a differently sized contour and pairs prior row `i` with normal/sample row `i`. Representative arrays have 305–307 versus 238–239 points. This is invalid geometric correspondence. M4R evaluates the prior exactly at each resampled point and passes pointwise tests.
2. **Direct baseline:** `evaluate_baseline.py` was rerun to `baseline_reproduction/`; all 125 images succeeded. The 125 diameters match Phase 2B `P1_H0_baseline_saved` exactly; versus `H0_baseline`, max diameter difference is 0.000107 mm. The 15 development reproducibility rows match exactly.
3. **Representation effects:** in paired D/H2 measurements, rounding changes MAE by +0.00149 mm (95% position-cluster CI +0.00045 to +0.00254). Rasterizing and re-extracting matched the rounded branch on these contours. Resampling shifts MAE by -0.00318 mm (CI -0.00840 to +0.00161); raster+resampling by -0.00214 mm (CI -0.00781 to +0.00294). These are small relative to the M3B shift.
4. **M3B:** M3B original bias is -0.37833 mm / MAE 0.37833 mm; float branch bias is -0.37854 mm / MAE 0.37854 mm. Their MAE difference is ~0.00021 mm. Prior Phase 3 reports average signed normal displacement -0.651 px. Re-rasterization does not explain the observed result. In the supersampled synthetic audit (six geometries, ten phases, area integration, 0.8 px blur, contrast inversion and low contrast), erf-center mean error is 0.000 px for ideal area-integrated, inverted and low-contrast conditions and -0.003 px under blur; maximum absolute error is 0.05–0.10 px. A two-step sidewall profile shifts the fitted center +0.60 px and the simple shadow profile +0.05 px (both signs unchanged under inversion). These simplified profile models show that model mismatch can move an erf fit, but neither reproduces the observed real-image negative shift. Pixel convention and basic blur/contrast do not explain the approximately -0.65 px M3B normal displacement; illumination, material transitions, contour initialization and other image-formation effects remain unresolved.
5. **M4/M5:** corrected M4R remains worse than M0F: all-data MAE 0.20969 vs 0.12527 mm; holdout 0.18313 vs 0.10688 mm. M5R MAE is 0.24446 mm; holdout 0.26227 mm. Paired cluster-bootstrap MAE degradation versus M0F is +0.08506 mm (95% CI +0.04403 to +0.12563) for M4R, and +0.12001 mm (+0.05139 to +0.18858) for M5R. Neither should be promoted.

## Method comparison, D/H2

| Method | All bias (mm) | All MAE (mm) | All RMSE (mm) | Holdout MAE (mm) | Holdout RMSE (mm) | Success |
|---|---:|---:|---:|---:|---:|---:|
| M0F | +0.12451 | 0.12527 | 0.15135 | 0.10688 | 0.13057 | 125/125 |
| M0R | +0.12617 | 0.12675 | 0.15174 | — | — | 125/125 |
| M0Raster | +0.12617 | 0.12675 | 0.15174 | — | — | 125/125 |
| M0S | +0.12057 | 0.12204 | 0.14691 | — | — | 125/125 |
| M0RS | +0.12210 | 0.12320 | 0.14725 | — | — | 125/125 |
| M3B original | -0.37833 | 0.37833 | 0.38411 | 0.38101 | 0.38466 | 125/125 |
| M3B float | -0.37854 | 0.37854 | 0.38435 | 0.38128 | 0.38497 | 125/125 |
| M4 original | +0.04413 | 0.18969 | 0.22480 | 0.17101 | 0.19557 | 125/125 |
| M4R | +0.08628 | 0.20969 | 0.24975 | 0.18313 | 0.21295 | 125/125 |
| M5R | -0.22068 | 0.24446 | 0.27135 | 0.26227 | 0.28747 | 125/125 |


## Decision and remaining limits

Keep M0 as Phase 4's comparator; no new refinement is selected. Keep M4R as a corrected research implementation and retain old M4 results to preserve the negative result. Do not add 0.5 px or any fixed diameter/radius correction. H0 remains machine-frame baseline; D/H2 is not registered to the machine datum. Current images suffice to diagnose correspondence and compare contour pipelines, but not to establish the true top-surface boundary or absolute position accuracy.

Next evidence needed: independently survey board-to-machine origin/orientation and known standards; capture or annotate top-surface edges with clear separation from sidewall and shadow at center and field edges. Synthetic renderer covers rotated/straight edges, circles, annuli, rectangles and the listed photometric variants, but sidewall/shadow models are simplified one-dimensional steps and need real profile evidence. No 299-to-300 mm change is proposed. No need to re-shoot ChArUco solely for this Phase 3B result; machine registration and physical edge truth are separate missing evidence.

## Test and bundle status

Project tests: see `tests/project_test_results.txt`. Bundle self-containment and extracted-bundle verification: see `tests/bundle_test_results.txt` and bundle README. The four Phase 2B figures required by the existing integrity test are included in the bundle.
