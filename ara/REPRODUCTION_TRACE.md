# Reproduction Trace

## Current Valid Pipeline

The current valid engineering reproduction chain is:

`outputs/stage1/selected_images.csv`
-> `outputs/stage2c/corrected_centers`
-> `outputs/stage3_corrected/graphs`
-> `outputs/stage4/graph_samples`
-> `outputs/stage5/synthetic labels`
-> `outputs/stage6 / outputs/stage6b diagnostics`
-> `outputs/stage7_geometry/geometry labels`
-> `outputs/stage8b enhanced EGNN`

## Valid Inputs and Outputs By Stage

| stage | valid input | valid output | status |
| --- | --- | --- | --- |
| Stage 1 | TEM ImageNet v1.3 scan | `outputs/stage1/selected_images.csv` | valid |
| Stage 2c | `outputs/stage1/selected_images.csv` and selected raw position files | `outputs/stage2c/corrected_centers` | valid |
| Stage 3 corrected | `outputs/stage2c/corrected_centers` | `outputs/stage3_corrected/graphs` | valid |
| Stage 3c | `outputs/stage3_corrected/graph_stats.csv` | manual `train_candidate` QA | valid |
| Stage 4 | `outputs/stage3_corrected/graphs` | `outputs/stage4/graph_samples` | valid |
| Stage 5 | Stage 4 main graph samples | `outputs/stage5/synthetic_graph_samples.pkl` | valid synthetic intensity task |
| Stage 6 | Stage 5 synthetic labels | `outputs/stage6` | failure evidence only |
| Stage 6b | Stage 6 outputs and Stage 5 data | `outputs/stage6b` | valid diagnostic evidence |
| Stage 7 | Stage 4 main graph samples | `outputs/stage7_geometry/geometry_graph_samples.pkl` | valid synthetic geometry task |
| Stage 8 | Stage 7 geometry labels | `outputs/stage8_geometry_egnn` | failure evidence only |
| Stage 8b | Stage 7 geometry labels and Stage 8 outputs | `outputs/stage8b` | valid coordinate-pathway diagnostic |

## Invalidated / Superseded Chain

- `outputs/stage2/position_centers` used `raw_xy` and is superseded by `outputs/stage2c/corrected_centers`.
- `outputs/stage3` used old raw_xy centers and is invalidated.
- Stage 6 metrics are retained only as intensity synthetic task failure evidence; they are not real defect performance.
- Stage 8 original EGNN-like random-level result is retained only as coordinate-injection failure evidence; it cannot be interpreted as proof that coordinates are useless.

## Current Main Training Candidate Images

`14167, 13231, 14113, 13411, 13987, 08281`

## QA-only / Failure-case Images

`08092, 04726, 00748, 00298, 13825, 06958`

## Evidence Boundary

All current graph labels are synthetic. No current output establishes real TEM
vacancy, vacancy-line, or defect classification performance.
