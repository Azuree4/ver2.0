# Error budget status

This is an inventory, not an RSS total. Error components are not combined because independence/distributions and several uncertainties are unknown.

| Source | Evidence / current quantification | Status / missing evidence |
|---|---|---|
| Calibration target geometry | Measured internal pitches imply X=25.1775, Y=24.9700 mm; calibration RMS K0/K1 ≈0.3533/0.3534 px | Span measurements lack uncertainty; outer vs internal spans differ |
| Intrinsic calibration | 19 views, 1,026 corners; LOIO diagnostics in calibration JSON | Residuals do not establish absolute accuracy or target flatness |
| Lens distortion | Stored 5-coefficient OpenCV D and displacement grid | No independent distortion artefact |
| Camera pose | Height/tilt recovered from H/PnP; nominal height about 445 mm, tilt about 0.801° for H0 audit | Sensitive to H/world frame; not interchangeable with 435 mm housing distance |
| Homography | H0 manual five-point fit; Phase 2/2B board candidates | Machine origin registration/edge coverage not independently verified |
| Board-to-machine registration | Not established for local ChArUco models | Dominant unresolved absolute coordinate term |
| Thickness | Nominal 2 mm and pinhole plane compensation | Actual thickness, flatness and support height uncertainty missing |
| Pixel sampling/undistort | Baseline contour integer-valued; K raster 1920x1080; transforms tested | Resampling/re-rasterization and pixel-center convention need Phase 3B |
| Segmentation | Locked M0, 125-image detection/fit results | Boundary label absent; illumination/background condition dependence |
| Sidewall/shadow | Synthetic multi-transition profiles; real normal samples show multiple peaks | Physical top-edge identity cannot be confirmed from current RGB captures |
| Contour localization | M0 vs M2–M5 diameter comparison; synthetic point error | M4 correspondence defect; M5 semantics differ from intended combined method |
| Geometric fitting | Circle RANSAC, inlier/RMSE fields in CSVs | Circle model suitable only for current annular circular workpiece |
| Reference measurement | Diameter metadata 41.9125 mm from caliper readings | Caliper calibration/uncertainty and orientation records absent |
| Repeatability | Five captures at 25 positions; per-position/pool estimates | Camera/lighting drift and repositioning components not separately controlled |

Absolute machine accuracy remains unverified. Report fit residual, ChArUco relative-spacing, rigid-shape RMSE, diameter MAE, and repeatability separately.
