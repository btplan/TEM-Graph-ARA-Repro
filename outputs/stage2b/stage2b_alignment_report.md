# Stage 2b Position Alignment Diagnostic

## Scope
This diagnostic checks whether TEM ImageNet position files are correctly parsed,
matched to selected image files, and overlaid in the intended coordinate system.
It does not overwrite Stage 2 centers CSV files.

## Required Caution
- We cannot currently assume that TEM ImageNet position coordinates are already
  correctly aligned with atom columns in the selected images.
- The coordinate interpretation must be confirmed before continuing Delaunay
  graph construction or graph sample extraction.
- If none of the tested coordinate interpretations aligns, the project must
  fall back to image-based atom localization.
- Position coordinates are atom-center references only; they are not normal /
  defect / vacancy graph classification labels.

## Parameters
- seed: 42
- local_radius: 3
- random_points: 512
- random background points are shared across transforms for each image
- transforms: raw_xy, swapped_yx, raw_xy_minus1, swapped_yx_minus1, flip_y, flip_x, swapped_flip_y, swapped_flip_x

## Outputs
- alignment_scores_csv: outputs/stage2b/alignment_scores.csv
- position_file_preview_csv: outputs/stage2b/position_file_preview.csv
- alignment_overlays_dir: outputs/stage2b/alignment_overlays

## Transform Recommendation Counts
raw_xy_minus1:2, swapped_yx_minus1:10

## Per-Image Summary
| image_id | position_count | centers_count | recommended_transform | status | best_score | bright_top | dark_top | notes |
| --- | ---: | ---: | --- | --- | ---: | --- | --- | --- |
| 14167 | 128 | 128 | raw_xy_minus1 | candidate_transform | 88.429432 | flip_x:96.676606 | raw_xy:-64.891795 | raw_range_no_zero_values_possible_1_based;minus1_reduces_oob:15:0 |
| 13231 | 256 | 256 | swapped_yx_minus1 | candidate_transform | 109.129924 | swapped_yx_minus1:109.129924 | flip_y:27.848827 | raw_range_no_zero_values_possible_1_based |
| 14113 | 128 | 128 | swapped_yx_minus1 | candidate_transform | 86.865460 | swapped_yx_minus1:86.865460 | flip_x:61.626169 | raw_range_no_zero_values_possible_1_based |
| 08092 | 72 | 72 | swapped_yx_minus1 | candidate_transform | 180.306675 | swapped_yx_minus1:180.306675 | swapped_flip_y:11.012575 | raw_range_no_zero_values_possible_1_based |
| 13411 | 196 | 196 | swapped_yx_minus1 | candidate_transform | 120.115637 | swapped_yx_minus1:120.115637 | raw_xy_minus1:89.677288 | raw_range_no_zero_values_possible_1_based |
| 13987 | 98 | 98 | swapped_yx_minus1 | candidate_transform | 144.900659 | swapped_yx_minus1:144.900659 | swapped_flip_y:62.539418 | raw_range_no_zero_values_possible_1_based |
| 04726 | 21 | 21 | raw_xy_minus1 | candidate_transform | 131.673955 | raw_xy_minus1:131.673955 | flip_x:-94.618562 | raw_range_no_zero_values_possible_1_based |
| 00748 | 8 | 8 | swapped_yx_minus1 | candidate_transform | 228.025510 | swapped_yx_minus1:228.025510 | swapped_flip_x:20.090561 | raw_range_no_zero_values_possible_1_based |
| 00298 | 22 | 22 | swapped_yx_minus1 | candidate_transform | 171.181818 | swapped_yx_minus1:171.181818 | flip_y:-18.839981 | raw_range_no_zero_values_possible_1_based |
| 08281 | 43 | 43 | swapped_yx_minus1 | candidate_transform | 143.010441 | swapped_yx_minus1:143.010441 | swapped_flip_x:-9.741101 | raw_range_no_zero_values_possible_1_based |
| 13825 | 61 | 61 | swapped_yx_minus1 | candidate_transform | 168.092221 | swapped_yx_minus1:168.092221 | swapped_flip_x:-1.349331 | raw_range_no_zero_values_possible_1_based |
| 06958 | 14 | 14 | swapped_yx_minus1 | candidate_transform | 87.908163 | swapped_yx_minus1:87.908163 | swapped_flip_y:-7.830175 | raw_range_no_zero_values_possible_1_based |

## Score Interpretation
`score_bright` uses the average of local maximum and local mean intensity near
transformed coordinates versus a shared random local mean. `score_dark` uses the
shared random local mean versus the average of local minimum and local mean.
Both are reported because atomic-resolution TEM contrast can be bright-column or
dark-column depending on imaging conditions. These simple metrics are screening
evidence and must be checked visually in the generated overlay HTML files.
