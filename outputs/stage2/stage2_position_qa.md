# Stage 2 Position Centers QA

## Scope
The current mainline uses TEM ImageNet v1.3 position files as oracle atom
centers. This is an engineering substitute for the paper's multi-scale U-Net
atom localization module.

This isolates localization error so the project can prioritize reproducing
Delaunay graph construction, graph sample extraction, and later EGNN experiments.

## Label Policy
- position files are atom center references for localization.
- position files are not defect / normal / vacancy graph classification labels.
- later graph classification can only use synthetic labels, weak labels, or
  additional manual labels; it must not claim true defect labels.

## Results
- processed_images: 12
- centers_dir: outputs/stage2/position_centers
- overlays_dir: outputs/stage2/position_overlays
- summary_csv: outputs/stage2/position_centers_summary.csv
- warning_or_fail_count: 1

## Per-Image QA
| image_id | n_centers | qa_status |
| --- | ---: | --- |
| 14167 | 128 | warning:coordinate_out_of_bounds:15 |
| 13231 | 256 | pass |
| 14113 | 128 | pass |
| 08092 | 72 | pass |
| 13411 | 196 | pass |
| 13987 | 98 | pass |
| 04726 | 21 | pass |
| 00748 | 8 | pass |
| 00298 | 22 | pass |
| 08281 | 43 | pass |
| 13825 | 61 | pass |
| 06958 | 14 | pass |

## Generated Files
- centers: outputs\stage2\position_centers\14167_centers.csv
- centers: outputs\stage2\position_centers\13231_centers.csv
- centers: outputs\stage2\position_centers\14113_centers.csv
- centers: outputs\stage2\position_centers\08092_centers.csv
- centers: outputs\stage2\position_centers\13411_centers.csv
- centers: outputs\stage2\position_centers\13987_centers.csv
- centers: outputs\stage2\position_centers\04726_centers.csv
- centers: outputs\stage2\position_centers\00748_centers.csv
- centers: outputs\stage2\position_centers\00298_centers.csv
- centers: outputs\stage2\position_centers\08281_centers.csv
- centers: outputs\stage2\position_centers\13825_centers.csv
- centers: outputs\stage2\position_centers\06958_centers.csv
- overlay: outputs\stage2\position_overlays\14167_position_overlay.png
- overlay: outputs\stage2\position_overlays\13231_position_overlay.png
- overlay: outputs\stage2\position_overlays\14113_position_overlay.png
- overlay: outputs\stage2\position_overlays\08092_position_overlay.png
- overlay: outputs\stage2\position_overlays\13411_position_overlay.png
- overlay: outputs\stage2\position_overlays\13987_position_overlay.png
- overlay: outputs\stage2\position_overlays\04726_position_overlay.png
- overlay: outputs\stage2\position_overlays\00748_position_overlay.png
- overlay: outputs\stage2\position_overlays\00298_position_overlay.png
- overlay: outputs\stage2\position_overlays\08281_position_overlay.png
- overlay: outputs\stage2\position_overlays\13825_position_overlay.png
- overlay: outputs\stage2\position_overlays\06958_position_overlay.png
