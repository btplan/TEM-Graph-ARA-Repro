# Stage 2c Corrected Centers Summary

## Scope
Stage 2c regenerates atom center CSV files with a single manually selected
coordinate interpretation for all selected images.

## Decision
- Stage 2 original raw_xy parsing is incorrect.
- Stage 2b manual review found the second overlay interpretation to be most
  accurate.
- The selected interpretation is swapped_yx: x = second column, y = first
  column.
- No minus1 offset is applied.

## Downstream Boundary
- Later Delaunay graph construction must use
  outputs/stage2c/corrected_centers.
- Previous Stage 3 graph results based on raw_xy Stage 2 centers are invalid
  and must be rerun.
- This stage does not run Delaunay, extract graph samples, create weak labels,
  or train models.

## Results
- processed_images: 12
- warning_or_fail_count: 1
- corrected_centers_dir: outputs/stage2c/corrected_centers
- corrected_overlays_dir: outputs/stage2c/corrected_overlays
- corrected_summary_csv: outputs/stage2c/corrected_centers_summary.csv

## Per-Image Summary
| image_id | n_centers | n_in_bounds | n_out_of_bounds | qa_status | notes |
| --- | ---: | ---: | ---: | --- | --- |
| 14167 | 128 | 113 | 15 | warning | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 13231 | 256 | 256 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 14113 | 128 | 128 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 08092 | 72 | 72 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 13411 | 196 | 196 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 13987 | 98 | 98 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 04726 | 21 | 21 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 00748 | 8 | 8 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 00298 | 22 | 22 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 08281 | 43 | 43 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 13825 | 61 | 61 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |
| 06958 | 14 | 14 | 0 | pass | manual_stage2b_review_selected_overlay_2_swapped_yx;no_minus1_applied |

## Generated Files
- corrected_centers: outputs\stage2c\corrected_centers\14167_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\13231_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\14113_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\08092_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\13411_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\13987_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\04726_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\00748_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\00298_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\08281_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\13825_centers.csv
- corrected_centers: outputs\stage2c\corrected_centers\06958_centers.csv
- corrected_overlay: outputs\stage2c\corrected_overlays\14167_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\13231_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\14113_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\08092_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\13411_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\13987_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\04726_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\00748_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\00298_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\08281_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\13825_corrected_overlay.png
- corrected_overlay: outputs\stage2c\corrected_overlays\06958_corrected_overlay.png
