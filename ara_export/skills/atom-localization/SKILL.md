# atom-localization

## Purpose
Document the atom localization workflow for reviewed TEM images.

## Inputs
- selected_images.csv approved by manual review
- configs/*.yaml
- TEM ImageNet image files
- TEM ImageNet position and positionRadius files for coordinate diagnostics

## Outputs
- atom coordinate CSV files
- localization overlays
- alignment diagnostic overlays
- quality logs and reports

## Rules
- Do not treat TEM ImageNet position files or generated weak labels as ground
  truth unless independently verified.
- Position files are atom-center references only, not defect / normal / vacancy
  graph classification labels.
- Record parameters, failures, fallback behavior, and reruns in
  ara/EXPLORATION_LOG.md.

## Stage 2 Position Centers
- Current mainline uses TEM ImageNet position files as oracle atom centers.
- This replaces U-Net atom localization for the first engineering reproduction
  pass.
- Generated centers CSV files live in outputs/stage2/position_centers.
- Generated overlay QA PNG files live in outputs/stage2/position_overlays.
- This output is now considered provisional until Stage 2b alignment is
  confirmed.

## Stage 2b Position Alignment Diagnostic
- Reason: Stage 3 overlays suggested that red TEM ImageNet position points may
  not align with atom columns or lattice points.
- Procedure: run scripts/stage2b_position_alignment_diagnostic.py with
  configs/stage2b_position_alignment.yaml.
- Tested coordinate interpretations: raw_xy, swapped_yx, raw_xy_minus1,
  swapped_yx_minus1, flip_y, flip_x, swapped_flip_y, swapped_flip_x.
- Alignment scores use local max, local mean, local min, and a shared random
  background sample per image; bright-column and dark-column scores are both
  retained.
- Outputs: outputs/stage2b/alignment_scores.csv,
  outputs/stage2b/position_file_preview.csv, per-image overlay compare
  HTML/PNG files in outputs/stage2b/alignment_overlays, and
  outputs/stage2b/stage2b_alignment_report.md.
- The automatic numeric recommendation is diagnostic evidence only. It was
  superseded by human visual review, which selected overlay 2 / swapped_yx for
  all selected images.
- Guardrail: do not proceed to Delaunay graph/sample/model stages until the
  coordinate interpretation is visually confirmed.
- If all transforms fail for an image, switch to image-based atom localization
  instead of using TEM ImageNet position as oracle centers.


## Stage 2c Corrected Centers
- Stage 2 raw_xy position parsing is incorrect for the selected data.
- Stage 2b manual review chose overlay 2, corresponding to swapped_yx.
- Uniform transform: x = second column, y = first column.
- No minus1 offset is applied.
- Corrected centers live in outputs/stage2c/corrected_centers.
- Corrected overlays live in outputs/stage2c/corrected_overlays.
- Downstream Delaunay must use Stage 2c outputs; previous raw_xy Stage 3 graphs
  are invalid and need rerun.


## Known Failure Modes and Fixes
- Failure mode: TEM ImageNet position files may be row,column / y,x rather than
  x,y.
- Fix: run multi-transform alignment diagnostics and visually inspect overlay
  contact sheets before Delaunay graph construction.
- Failure mode: raw_xy centers can produce plausible CSV files but wrong
  overlays.
- Fix: treat Stage 2 raw_xy outputs as provisional until Stage 2b/2c confirms
  coordinate interpretation.
- Failure mode: position centers are atom-center references, not graph
  classification labels.
- Fix: keep defect / normal labels separate and mark synthetic labels with
  explicit label_source.
