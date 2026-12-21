# Parameters and configuration sources

| Parameter | Value | Unit / type | Classification | Source / scope | Uncertainty / action |
|---|---:|---|---|---|---|
| Image resolution | 1920 x 1080 | px | verified for stored images | image audit, K0/K1 JSON | Recalibrate if resolution/crop/zoom changes |
| K0 fx,fy,cx,cy | 1135.217487,1124.021155,976.346157,539.322973 | px | stored fit | `camera_calibration_KD_reference.json` | calibration fit uncertainty in Phase 1B outputs |
| K0 distortion | [0.00069046, 0.02274893, 0.00041411, 0.00227639, -0.03473953] | OpenCV coefficients | stored fit | same | camera/lens settings dependent |
| K1 fx,fy,cx,cy | 1131.012139,1129.210642,975.747382,539.298231 | px | research fit | `01b.../calibration_results.json` | derived from uncertain measured board geometry |
| new_K | K (for current undistorted processing) | px matrix | current convention | calibration JSON and pipeline code | Must match the pixel frame of H |
| Workspace X,Y | 299,300 | mm | declared, unverified measurement | `homography_machine.json` | Do not normalize to 300; obtain independent dimensions/tolerance |
| Bed Z | 0 | mm | coordinate convention | homography/pose code | Mechanical datum flatness unknown |
| Piece thickness | 2.0 | mm | nominal | scripts/configs, Phase 3 frozen config | Measure actual pieces; must be parameterized |
| ChArUco squares | 10 x 7 | count | configured | `measured_board_config.json` / calibration source | Confirm physical board revision |
| ChArUco square/marker | 25 / 18 | mm | nominal design | same | Different from measured derived pitch |
| Internal measured pitch X,Y | 25.1775,24.9700 | mm | measured spans + scale assumption | `01b.../measured_board_config.json` | Caliper uncertainty absent; spans disagree with outer dimensions |
| Dictionary | DICT_4X4_50 | enum | configured | calibration source | Confirm actual target |
| M0 segmentation | HSV S,V weights .7/.3; Gaussian kernel 3; Otsu; morphology kernel 3; scale 1 | mixed | locked/tuned on 15 R1 images | `best_vision_config.json` | Do not retune on holdout |
| RANSAC seed | 20261214 | integer | fixed for reproducibility | baseline/research source | Algorithm may still vary across library/platform versions |
| Reference diameter | 41.9125 | mm | metadata/caliper average | notes and evaluation scripts | Evaluation only; uncertainty not provided |
| Phase 3 resample step/search | 1.5 / 5.0 | px | research tuned/frozen | `configs/phase3_boundary.json` | Phase 3B correspondence/center convention audit |
| Phase 3 sigma values | .5,.8,1.0,1.2 | px | experimental sweep | same config | No tested gain |
| Phase 3 fit gate | 0.75 mm tolerance; 160 iterations | mm/count | research config | same config | Preserve output comparability |
| Dataset split | 15 dev, 60 repeats at dev positions, 50 unseen-position holdout | captures | fixed | Phase 2B CSV/manifests | Never modify silently |

There is not yet one executable configuration object for every phase. Root calibration/H/config files and per-phase research JSON are authoritative for their current scripts. Constants duplicated in scripts are technical debt; consolidate only after isolated regression proves numerical equivalence. Ground-truth values must not enter recognition/boundary methods.
# Phase 4A extraction parameters (research config)

Source: `configs/phase4a_instances.json`.

| Parameter | Value | Unit / meaning |
|---|---:|---|
| Foreground connectivity | 8 | pixel adjacency; background uses 4-connectivity |
| Minimum extracted area | 1 | px²; retain all detected components |
| Possible-noise flag threshold | 16 | px²; provisional quality flag only; not an exclusion or physical feature-size claim |
| M0 Gaussian blur | 3 | px kernel |
| M0 morphology | 3 | px elliptical open then close; exact frozen baseline behavior |
| Workpiece top thickness | 2.0 | mm nominal, applied once for H0 plane conversion |

