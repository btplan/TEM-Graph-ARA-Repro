# Experiments

This file summarizes Stage 1 through Stage 8b with input, output, result, and validity status.

| stage | input | output | result | status |
| --- | --- | --- | --- | --- |
| Stage 1 | TEM ImageNet v1.3 scan | `outputs/stage1/selected_images.csv` | 12 images manually accepted after v2 re-screen | valid |
| Stage 2 | selected images and position files | `outputs/stage2/position_centers` | initial raw_xy centers generated | superseded |
| Stage 2b | Stage 2 centers and overlays | `outputs/stage2b/stage2b_alignment_report.md` | raw_xy found unreliable; manual overlay review selected swapped_yx | valid diagnostic |
| Stage 2c | selected images and position files | `outputs/stage2c/corrected_centers` | corrected centers generated with x=col2, y=col1 | valid |
| Stage 3 old | Stage 2 raw_xy centers | `outputs/stage3` | Delaunay graph built from wrong centers | invalidated |
| Stage 3 corrected | Stage 2c corrected centers | `outputs/stage3_corrected/graphs` | corrected Delaunay graph generated for all 12 images | valid |
| Stage 3c | corrected graph stats and overlays | `outputs/stage3_corrected/manual_graph_qa.csv` | 08092 and 13825 downgraded to QA-only; 6 images remain main candidates | valid |
| Stage 4 | corrected graphs | `outputs/stage4/graph_samples` | 958 graph samples; 834 main_train_candidate samples | valid |
| Stage 5 | Stage 4 main samples | `outputs/stage5/synthetic_graph_samples.pkl` | 2502 balanced intensity synthetic samples | valid synthetic task |
| Stage 6 | Stage 5 synthetic samples | `outputs/stage6` | EGNN with/without coords trained; test normal_f1=0 | failure evidence only |
| Stage 6b | Stage 5/6 outputs | `outputs/stage6b` | domain shift diagnosed; test normal feature mean lower than train normal | valid diagnostic |
| Stage 7 | Stage 4 main samples | `outputs/stage7_geometry/geometry_graph_samples.pkl` | 2502 geometry synthetic samples; features and edge_index unchanged | valid synthetic task |
| Stage 8 | Stage 7 geometry samples | `outputs/stage8_geometry_egnn` | original EGNN-like coordinate injection near random | failure evidence only |
| Stage 8b | Stage 7/8 outputs | `outputs/stage8b` | geometry statistics baseline macro F1 0.8986; enhanced EGNN with_coords 1.0 vs without_coords 0.1667 | valid coordinate-pathway diagnostic |

## Effective Pipeline

`outputs/stage1/selected_images.csv`
-> `outputs/stage2c/corrected_centers`
-> `outputs/stage3_corrected/graphs`
-> `outputs/stage4/graph_samples`
-> `outputs/stage5/synthetic labels`
-> `outputs/stage6 / outputs/stage6b diagnostics`
-> `outputs/stage7_geometry/geometry labels`
-> `outputs/stage8b enhanced EGNN`

## Superseded / Invalidated Outputs

- `outputs/stage2/position_centers`: superseded by Stage 2c because raw_xy was incorrect.
- `outputs/stage3`: invalidated because it used raw_xy centers.
- `outputs/stage6`: retained only as synthetic intensity failure evidence.
- `outputs/stage8_geometry_egnn`: retained only as original coordinate-injection failure evidence.
