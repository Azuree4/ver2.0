# Roadmap

## Current phase: Phase 4A instance extraction implemented; annotation validation remains open

### Completed: Phases 1?3B
Calibration and geometry candidates, locked M0/H0 baseline, Phase 2B evaluation, and Phase 3B boundary implementation audit are recorded in `ket_qua/`. Keep historical conclusions and protected artifacts unchanged.

### Phase 4A: multi-instance extraction and topology (implemented, research)
- M0 foreground mask, connected components, RETR_TREE hierarchy, original component-mask retention, descriptors, quality flags, JSON/CSV export, CLI and synthetic tests are complete.
- Validate candidate splits, small regions, holes, and touching cases against reviewed real instance annotations before claiming real-image accuracy.

### Phase 4B/4C: classification and pose (not started)
Classify `vanh_khuyen`, `hinh_chu_nhat`, and `mo_bia`; estimate center/orientation with symmetry ambiguity and confidence. Require labeled examples and review the Phase 4A extraction limits before implementation. No GUI or video tracking in the present phase.

### Geometry gate for machine-frame claims
Retain the declared 299 x 300 mm workspace and H0 baseline until measured evidence supports changes. Survey board-to-machine origin/orientation and validate known standards across the field. D/H2 is not machine-registered.

### Phase 5: engraving content alignment simulation (not started)
Workpiece-local coordinates, safe regions/holes, design placement and visual validation only; no engraver control.

### Phase 6: final experimental evaluation (not started)
Classification, position/orientation, repeatability, robustness, runtime and uncertainty evaluation against independent ground truth.
