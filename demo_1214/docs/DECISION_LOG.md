# Decision log (ADR)

Status key: ACCEPTED means a project constraint/working baseline, not a claim of universal scientific validity; PROVISIONAL means evidence is incomplete; REJECTED_FOR_CURRENT_CONDITIONS means do not promote under the tested conditions; UNDER_INVESTIGATION remains open.

## ADR-001 — Traditional image processing is the principal approach
- Date: 2026-12-14; Status: ACCEPTED.
- Context/alternatives: research scope includes flat non-overlapping pieces; deep detector or classical vision.
- Evidence/decision: current locked pipeline is conventional HSV background subtraction, contouring and geometric fit; no YOLO dependency in this project pipeline.
- Consequences/revisit: keep detector-independent shape work in future phases; revisit only with new scope/evidence.

## ADR-002 — Do not map piece contours from CAD/DXF
- Date: 2026-12-14; Status: ACCEPTED (scope constraint).
- Decision: image observations define object geometry; design input may later be used for alignment simulation, not boundary mapping.

## ADR-003 — Bed Z=0 and ray/plane thickness model
- Date: 2026-12-14; Status: PROVISIONAL.
- Evidence: Phase 2/2B code intersects camera rays with a plane offset by nominal 2 mm; camera pose comes from H/PnP. No independent height/flatness uncertainty budget.
- Decision: retain parameterized thickness compensation for analysis; verify sign/frame/pose independently before absolute-accuracy claims.

## ADR-004 — Use measured per-axis board pitch as a candidate, not truth
- Date: 2026-12-14; Status: PROVISIONAL.
- Evidence: internal-span-derived pitch is X=25.1775, Y=24.9700 mm; assumption is uniform axis scale and orthogonality; no caliper uncertainty. K0/K1 reprojection RMS is effectively similar.
- Decision: do not force equal physical pitch; preserve both K0 and K1 experiments.

## ADR-005 — H0 remains the machine-frame baseline
- Date: 2026-12-14; Status: ACCEPTED as reference.
- Evidence: manual points and declared 299x300 frame are the only current machine-frame definition. Fitting residuals are training residuals, not independent checks.
- Decision/consequence: do not overwrite H0; any recalibration is a separate candidate and needs known board-to-machine registration.

## ADR-006 — D/H2 is the main geometry research candidate
- Date: 2026-12-14; Status: PROVISIONAL.
- Evidence: lowest Phase 2B independent rigid-shape RMSE (0.18684 mm) among listed variants, after SE(2) alignment. D/H2 has no verified machine-origin registration; M0 diameter MAE 0.12527 mm.
- Decision: retain only as research candidate; do not switch production.

## ADR-007 — D/H1 is a geometry comparator
- Date: 2026-12-14; Status: PROVISIONAL. Retain as alternative derivation/comparator; no proof that it is globally accurate.

## ADR-008 — A/H2 is a diameter-evaluation comparator
- Date: 2026-12-14; Status: PROVISIONAL.
- Evidence: geometry-isolation diameter MAE 0.06554 mm; local board origin is not a verified machine origin.
- Decision: do not select a machine H on diameter MAE alone.

## ADR-009 — M0 is the baseline contour method
- Date: 2026-12-14; Status: ACCEPTED as reference.
- Evidence: frozen config and saved 125-image result; Phase 3 M0 is linked to immutable Phase 2B M0.

## ADR-010 — Do not add Gaussian M1 to active processing
- Date: 2026-12-14; Status: REJECTED_FOR_CURRENT_CONDITIONS.
- Evidence: all tested blur sigmas increased D/H2 diameter MAE (0.175–0.322 vs M0 0.125 mm).
- Revisit only if acquisition/optics change or a new independently validated estimator requires filtering.

## ADR-011 — M2/M3A/M3B/M4/M5 are not production methods
- Date: 2026-12-14; Status: REJECTED_FOR_CURRENT_CONDITIONS.
- Evidence: no real-image diameter MAE gain; M4 correspondence and M5 integration questions remain.

## ADR-012 — Preserve M3B negative result
- Date: 2026-12-14; Status: PROVISIONAL research record.
- Evidence: MAE 0.37833 mm, while pooled repeatability can be favorable in some reports; systematic bias dominates. No fixed offset correction.

## ADR-013 — Audit M4/M5 before efficacy statements
- Date: 2026-12-14; Status: UNDER_INVESTIGATION.
- Evidence: M4 prior correspondence is inconsistent after contour resampling; M5 code does not consume M4 prior. Resolve in Phase 3B.

## ADR-014 — No fixed offset, diameter correction, or spatial lookup
- Date: 2026-12-14; Status: ACCEPTED.
- Context/evidence: 25 positions are insufficient to justify a production correction; reference diameter cannot tune the model. Revisit only with independent standards, a physical model, and predeclared validation.
# Decision 2026-12-14 — keep M0, do not promote M4R/M5R

The Phase 3B audit corrected M4's correspondence implementation, but the fixed M4 candidate rule yielded worse all-data and holdout D/H2 diameter MAE than M0F. M5R was also worse and had lower accepted-boundary coverage. Keep M0 as Phase 4's measurement comparator and retain M4R/M5R only as research code. This is not a production approval or absolute machine-position claim. Preserve H0, D/H2, calibration, dimensions and all prior results. Evidence: `ket_qua/03b_boundary_audit/phase3b_final_report.md`, paired position-cluster bootstrap table, and Phase 3B test logs.

# Decision 2026-12-15 — preserve M0 and extract every component for Phase 4A

Use frozen M0 foreground segmentation as the reproducible comparator; compare Phase 4A masks pixel-for-pixel with `optimize_threshold.candidate_mask`. Use 8-connected material foreground and 4-connected background; extract all components and retain original masks. `RETR_TREE` describes nested boundaries; geometric nesting does not merge independent connected material regions. Small components remain candidates and receive a provisional pixel-area noise flag. Do not infer class or pose. H0 output is tagged nominal machine frame; D/H2 remains unregistered. See `ket_qua/04a_instance_extraction/phase4a_final_report.md`.

