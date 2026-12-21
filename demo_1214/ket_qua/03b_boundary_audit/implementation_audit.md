# Phase 3B implementation audit

Date: 2026-12-14. Results are isolated in this directory; Phase 1–3 results and production configuration were not modified.

## Coordinate and geometry chain

The frozen workpiece mask is generated on the K0-undistorted image (`cv2.undistort(..., K0, D0, new_K=K0)`) with the locked segmentation config. The contour is extracted with `RETR_EXTERNAL` / `CHAIN_APPROX_NONE` and integer pixel coordinates. Phase 3 then maps contour coordinates back to raw pixels with `undistortPoints(..., P=None)` followed by `projectPoints`, and undistorts those points with the candidate K/D into the candidate K-undistorted frame. The candidate contour is rounded, filled with `fillPoly`, and extracted again. The grayscale profile image is separately undistorted from raw pixels into the candidate K frame. Thus the old refinement input has a second point-coordinate transform plus integer mask rasterization and a second contour extraction; the float branch skips the latter raster/extraction for measurement points but retains the same mask for material-side queries.

H consumes candidate-K-undistorted pixel coordinates and produces D/H2 local-board millimetres. D/H2 is not registered to the machine origin. Plane height compensation uses the camera-center-to-Z=0-point ray ratio `(abs(Cz)-z)/abs(Cz)`; this is the correct ray/plane intersection for a point whose Z=0 coordinate is given. It is not a constant pixel or diameter correction. Machine-frame H0 is separate. The workspace declaration remains 299 x 300 mm. The Phase 3 RANSAC settings are tolerance 0.75 mm, 160 iterations, RNG seed 20261214, at most 450 evenly selected points; circle gates remain the Phase 3 circularity/topology/inlier gates. No reference diameter enters refinement, candidate selection, priors, or fit.

The Phase 2B baseline pose and Phase 3 plane transform both use the stored camera center derived from pose. They must not be confused with the 435 mm housing measurement. The 445.409 mm estimate belongs to the frozen H pose derivation and is not an independent height measurement. `K0/D0` and `K1/D1` remain separate; the image is resampled once per candidate image transform, while contour points are transformed analytically between frames.

## Confirmed code defect

Old M4 computes `geometry_prior(cp, ...)` on the pre-resampled contour and then `refine()` resamples `cp`. The old prior has 305–307 rows for the representative captures while the resampled profile points have 238–239 rows; M4 then indexes both by the same integer `i`. Equal prefixes are not geometric correspondence. The new M4R evaluates the geometric projection function on the actual resampled `P`, checks `len(P)==len(T)==len(N)==len(prior)`, then projects the vector on the local normal. A test verifies prior values against direct recomputation at every P[i]. M4R holds the old candidate score and subpixel quadratic localization fixed so this experiment isolates correspondence.

M5 in the old Phase 3 is an erf-fit/confidence/MAD path and does not consume M4's prior. M5R is a new prior-aware, erf-fit and local robust-consistency diagnostic. It is not equivalent to a simple M4 fix and is not selected for production.

## Input ablation (paired, n=125)

`M0F` is the float-preserving candidate-frame contour. `M0R` rounds those same points. `M0Raster` additionally fills and extracts a contour; on this dataset the point set and circle measurements match M0R. `M0S` resamples the float contour; `M0RS` resamples the raster contour. All use D/H2 and the same downstream thickness projection and seeded circle fitter. Full per-image deltas are in `ablation_comparison.csv` and `measurements_by_image.csv`.

| Branch | Bias (mm) | MAE (mm) | RMSE (mm) | paired MAE delta vs M0F (mm) |
|---|---:|---:|---:|---:|
| M0F | 0.12451 | 0.12527 | 0.15135 | 0 |
| M0R | 0.12617 | 0.12675 | 0.15174 | +0.00149 |
| M0Raster | 0.12617 | 0.12675 | 0.15174 | +0.00146 |
| M0S | 0.12057 | 0.12204 | 0.14691 | -0.00318 |
| M0RS | 0.12210 | 0.12320 | 0.14725 | -0.00214 |
| M3B original | -0.37833 | 0.37833 | 0.38411 | +0.25205 |
| M3B float | -0.37854 | 0.37854 | 0.38435 | +0.25258 |

The pointwise paired position-cluster bootstrap has a 95% interval of [0.00045, 0.00254] mm for M0R-M0F MAE; M0S-M0F is [-0.00840, 0.00161] mm and M0RS-M0F is [-0.00781, 0.00294] mm. These are small compared with M3B's roughly 0.503 mm signed-diameter shift from M0F. Rounding is measurable but small; this test does not isolate a physical boundary error. M0Raster equals M0R under these particular integer polygon inputs and OpenCV implementation.

## M4/M5 and interpretation

| Method | All-data MAE (mm) | RMSE (mm) | Bias (mm) | Holdout MAE (mm) | Holdout RMSE (mm) |
|---|---:|---:|---:|---:|---:|
| M0F | 0.12527 | 0.15135 | +0.12451 | 0.10688 | 0.13057 |
| M4 original | 0.18969 | 0.22480 | +0.04413 | 0.17101 | 0.19557 |
| M4R | 0.20969 | 0.24975 | +0.08628 | 0.18313 | 0.21295 |
| M5R | 0.24446 | 0.27135 | -0.22068 | 0.26227 | 0.28747 |

M4R fixes the index-correspondence defect, but it does not improve diameter MAE versus M0F or old M4. Its paired MAE increase over M0F is +0.0851 mm (95% position-cluster bootstrap CI [+0.0440,+0.1256]); M5R is +0.1200 mm ([+0.0514,+0.1886]). M4R/M5R therefore remain research diagnostics. The M4 fix is correct in implementation terms, while the evidence does not support selecting its edge candidate policy.

The old Phase 3 M3B report shows mean signed normal displacement around -0.651 px; the Phase 3B paired diameter shift is -0.503 mm versus M0F. Float preservation changes that diameter shift by only about -0.0002 mm. This rejects rounding/re-rasterization as the main cause of the M3B result. `synthetic_validation/synthetic_localization.csv` tests six shape/edge geometries over ten phases, area integration, 0.8 px blur, contrast inversion and low contrast; erf-center error stays near zero for these idealized profiles (condition means 0 to -0.003 px; max absolute 0.05–0.10 px). Simplified sidewall and shadow profiles create +0.60 px and +0.05 px offsets, not the observed negative shift. These results show the shift is not explained by the pixel-cell convention or simple blur/contrast, while real optical/material effects remain unknown. The reported M3B shift is not a universal -0.48 px offset and must not be corrected by adding 0.5 px.

## Limits and decision

This audit does not establish absolute machine position or physical top-surface boundary. D/H2 has no machine-origin registration. The synthetic renderer covers six geometries and subpixel/photometric variants; sidewall/shadow remain simplified one-dimensional profiles. Three representative grayscale/Lab channel profiles and float-vs-raster overlays are saved, but no color-assisted method was selected or validated. The direct raw-image M0 reproduction completed: all 125 captures succeeded, the 15 development reproduction checks are exact, and the full diameter table matches Phase 2B `P1_H0_baseline_saved` for all 125 images. No new image captures are required to establish the confirmed M4 indexing defect or the contour ablation; new top-surface truth imagery is needed to explain the remaining physical edge bias.

Recommendation: keep M0 as Phase 4's measurement comparator and do not promote M4R/M5R. Preserve M3B as negative evidence. Do not change calibration, H, thickness, dimensions, production configuration, or any prior result. Before absolute localization claims, provide independently surveyed board-to-machine registration and known standards at center/edges, plus reference top-surface boundary labels or suitable controlled captures.
