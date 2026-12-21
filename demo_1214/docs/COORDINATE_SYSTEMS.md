# Coordinate systems and transformations

| Frame | Origin / axes | Unit | Transform / cautions |
|---|---|---|---|
| Raw image | upper-left pixel center; u right, v down | px | Lens distorted; 1920x1080 |
| Undistorted image | upper-left in chosen K/new_K raster; u right, v down | px | `cv2.undistort(..., K,D,...,new_K)`; current new_K=K. H input is this frame. |
| Camera | optical center; OpenCV x right, y down, z forward | mm for pose | `X_cam=R X_world+t`; center `C=-Rᵀt`; optical axis `Rᵀ[0,0,1]`. |
| ChArUco board | configured corner ID 0/object-point origin; board x/y along board axes | mm | Local board frame; H1/H2 are not machine-frame transforms without registration. |
| Machine | declared O from marked sheet; +X right, +Y away/up, +Z from bed | mm | H0 maps undistorted pixels to declared machine plane. Extents declared 299x300; center-of-bed is not optical-axis foot. |
| Workpiece local | chosen center/orientation on observed piece | mm, rad | Not yet standardized; Phase 4/5 concern. |

## Forward mapping
`raw distorted pixel -> undistorted K pixel -> plane coordinate at Z=0 -> ray/plane intersection for top surface Z=h -> machine coordinate only when the homography is registered to machine frame -> workpiece local frame when its pose is estimated`.

`pixel_to_machine.pixel_to_machine()` accepts raw distorted pixels, undistorts once with K,D,P=K, then applies H. The inverse first applies H⁻¹ (which returns undistorted K pixels), normalizes with K only, and re-applies lens distortion via `projectPoints`; do not undistort the returned coordinate again. See `pixel_to_machine.py` and its Phase 1B/2B tests.

## Thickness and pose
Use camera ray intersections with the plane Z=h, not a global pixel offset. The sign of h depends on the chosen board/world frame; in D/H2's local pose the top is at Z=-2 mm because C_z is negative. Never infer the signed plane from a positive thickness alone. `camera_pose_from_h()` reconstructs an approximate pose from planar H and K; camera center, its perpendicular projection, optical-axis intersection, table geometric center, and housing distance are different quantities.

## Known frame hazards
- Double undistortion and double thickness compensation.
- Applying H in raw pixels when it expects undistorted K pixels; mixing K0/K1 or mismatched new_K.
- Treating local board coordinates as machine coordinates without board-to-machine registration.
- A single board-to-machine corner anchor fixes translation only; it does not validate board rotation, axis parallelism, or scale. The A/H2 lower-left paper-corner experiment is provisional and reported in `ket_qua/02c_AH2_paper_corner_anchor/`.
- Confusing camera center, optical-axis foot, and machine bed center.
- Mixing row/column with x/y, degree/radian, or millimeter/pixel.
- Inverse H gives undistorted pixels, not raw pixels.
- Phase 3 M4 predicted offsets and resampled contour samples are not correspondence-aligned; see ISSUE-004.

No verified board-to-machine transform is approved by this document; the single-anchor candidate remains research-only.
