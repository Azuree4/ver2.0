# Known issues

Severity: High = blocks absolute-coordinate/production claim; Medium = invalidates or limits a research comparison; Low = documentation/reproducibility quality. Status changes require evidence and a resolution criterion.

| ID | Severity / status | Evidence and files | Proposed verification / resolution criterion | Affected results |
|---|---|---|---|---|
| ISSUE-001 | High / OPEN | D/H2 board/local pose in `02b_geometry_validation`; no surveyed board-to-machine transform | Measure board origin and axis orientation against machine datums over full area; independent held-out checks pass | All D/H1,D/H2 machine-coordinate claims |
| ISSUE-002 | High / OPEN | `validation_summary.json` bbox only 711–1222 px; does not reach left/right workspace edges | Capture and register ChArUco/length standards near both margins and corners | Full-field homography conclusions |
| ISSUE-003 | Medium / OPEN | D/H2 M0 position regression: X slope +0.000807 mm/mm, R²=.608 across 25 means | Use independent known diameter/length at positions and assess geometry/segmentation separately | Phase2B/3 spatial interpretation |
| ISSUE-004 | High for M4 / CONFIRMED | `run_phase3_boundary.py` computes prior from `cp` before `refine`; `refine()` resamples internally, then indexes prior by resampled index | Pass aligned offsets at resampled points (or resample offsets consistently); unit-test known projective displacement on synthetic known geometry; rerun M4 in new output | M4 effectiveness result, sidewall-prior interpretation |
| ISSUE-005 | Medium / CONFIRMED | `vision/boundary/refine.py`: M5 follows M3B erf fit then confidence/MAD; does not apply M4 candidate prior | Specify intended M5 composition, implement/test if required, or rename/report current semantics | M5 result vs stated M4+M5 intent |
| ISSUE-006 | Medium / OPEN | Phase 3 calls `fillPoly` after rounding transformed contour then extracts `CHAIN_APPROX_NONE`; M0 is copied from saved Phase2B while refinement operates on re-rasterized/transformed contour | Implement controlled M0R/M0S/M0F ablation and compare point count/coverage/diameter | Attribution of changes to boundary refinement |
| ISSUE-007 | Medium / OPEN | Phase 3 M3B signed diameter bias ≈−0.3783 mm; reported −0.48 px radius estimate is not independently reproduced here | Audit profile polarity, chosen transition and fit residual; estimate bias only on development, validate independently | M3B absolute bias and repeatability trade-off |
| ISSUE-008 | Medium / OPEN | Baseline integer contour vs Phase 3 undistort/re-rasterized contours | Compare input contour geometry before applying candidate refiners; preserve same mask/contour | All M0-vs-refinement comparisons |
| ISSUE-009 | Medium / OPEN | Production uses `RETR_EXTERNAL`; real inner contours/holes/concavity not demonstrated | Evaluate labeled real pieces including holes/concavity with topology audit | Future piece classes |
| ISSUE-010 | High / OPEN | No absolute ground truth for center, orientation or top-surface edge | Surveyed XY/orientation and physical boundary standard over field | Absolute position/orientation claims |
| ISSUE-011 | Medium / OPEN | Phase 2 pose derived from planar H/PnP; pose refinement behavior not independently benchmarked | Compare IPPE/solvePnP refinement/reprojection and known-plane checks with fixed calibration | H2 pose candidates |
| ISSUE-012 | Medium / OPEN | User measured outer target spans 251.5x174.5 mm; internal pitch spans imply 10-pitch totals 251.775 and 7-pitch totals 174.79 mm; uncertainty not supplied | Re-measure physical board and inspect flatness/orientation; reconcile definitions/edges | K1, measured board geometry |
| ISSUE-013 | Low / OPEN | Root README and generated reports contain legacy encoding/mojibake in some text; paths/parameters duplicated across standalone scripts | Normalize edited docs as UTF-8; consolidate only with isolated numeric regression | Reproducibility/readability, not stored measurements |
| ISSUE-014 | Medium / OPEN | `~$results_baseline.xlsx` lock artifact is unreadable and may belong to an open workbook | Leave untouched until workbook closure/user confirms; exclude from hashes with status | Audit completeness only |

No issue above is marked resolved solely from a low fit residual. Phase 3B should address ISSUE-004/005/006/008 first.
# Phase 3B status updates (2026-12-14)

- ISSUE-004 (M4 prior correspondence): confirmed and corrected in the new research-only `vision/boundary/phase3b.py` M4R implementation. Prior is evaluated at resampled P; tests verify exact pointwise correspondence. The corrected method did not improve measurement MAE. Keep issue as **implementation fixed, efficacy unresolved**; old M4 output/code remain preserved for comparison.
- ISSUE-005 (M5 does not use M4 prior): confirmed. New M5R explicitly includes prior and local robust consistency, but MAE and holdout MAE are worse than M0; do not promote.
- ISSUE-006/008 (rounding/re-rasterization and contour equivalence): quantified for this D/H2 pipeline. Rounding has a small but detectable paired effect; M0Raster and M0R produced the same fit output on these integer polygon contours. This does not imply equivalence for other transforms/shapes.
- M3B spatial/profile bias: float preservation changes little. Synthetic pixel-cell test alone cannot explain physical edge localization; retain open pending controlled optical/material captures and profile evidence.

## Phase 4A issues (2026-12-15)
- ISSUE-015 (Medium / OPEN): M0 mask matches exactly, but connected components yield detached small regions and multiple components in some single-piece captures; instance masks/counts are not labeled. Annotate representative captures and quantify split/noise behavior before setting exclusion rules.
- ISSUE-016 (Medium / OPEN): contour rasterization differs from the original component mask along curved pixel boundaries. Keep original mask authoritative; quantify area/topology effects and validate against real annotations.
- ISSUE-017 (Medium / OPEN): `anh_phoi/` has no confirmed annotation convention. Review an instance-level manifest and resolve unreadable captures before making multi-workpiece performance claims.

