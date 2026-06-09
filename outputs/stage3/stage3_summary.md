# Stage 3 Delaunay Graph Summary

## Scope
All 12 selected images participate in Delaunay graph construction. This stage
does not delete low-point-count images upfront, but graph_stats.csv records
quality differences and train_candidate flags.

## Policy
- Later training should prioritize images with status=pass and n_nodes >= 40.
- Low-point-count images are retained for workflow validation, visualization,
  or failure-case analysis, not default primary training.
- Current graphs come from TEM ImageNet position centers and are an engineering
  reproduction of planar graph generation.
- This stage only generates atom graphs. It does not generate normal / defect /
  vacancy classification labels.

## Parameters
- edge_ratio: 1.45

## Results
- processed_images: 12
- pass_graphs: 8
- train_candidate_graphs: 8
- graph_stats_csv: outputs/stage3/graph_stats.csv
- graphs_dir: outputs/stage3/graphs
- overlays_dir: outputs/stage3/graph_overlays

## Per-Image Stats
| image_id | n_nodes | n_edges | status | train_candidate | notes |
| --- | ---: | ---: | --- | --- | --- |
| 14167 | 113 | 308 | pass | true | removed_out_of_bounds:15 |
| 13231 | 256 | 705 | pass | true |  |
| 14113 | 128 | 351 | pass | true |  |
| 08092 | 72 | 33 | pass | true |  |
| 13411 | 196 | 533 | pass | true |  |
| 13987 | 98 | 265 | pass | true |  |
| 04726 | 21 | 48 | small_graph | false | retained for QA/process validation, not primary training |
| 00748 | 8 | 15 | very_small_graph | false | retained for QA/process validation, not primary training |
| 00298 | 22 | 25 | small_graph | false | retained for QA/process validation, not primary training |
| 08281 | 43 | 106 | pass | true |  |
| 13825 | 61 | 54 | pass | true |  |
| 06958 | 14 | 29 | small_graph | false | retained for QA/process validation, not primary training |

## Generated Files
- nodes: outputs\stage3\graphs\14167_nodes.csv
- nodes: outputs\stage3\graphs\13231_nodes.csv
- nodes: outputs\stage3\graphs\14113_nodes.csv
- nodes: outputs\stage3\graphs\08092_nodes.csv
- nodes: outputs\stage3\graphs\13411_nodes.csv
- nodes: outputs\stage3\graphs\13987_nodes.csv
- nodes: outputs\stage3\graphs\04726_nodes.csv
- nodes: outputs\stage3\graphs\00748_nodes.csv
- nodes: outputs\stage3\graphs\00298_nodes.csv
- nodes: outputs\stage3\graphs\08281_nodes.csv
- nodes: outputs\stage3\graphs\13825_nodes.csv
- nodes: outputs\stage3\graphs\06958_nodes.csv
- edges: outputs\stage3\graphs\14167_edges.csv
- edges: outputs\stage3\graphs\13231_edges.csv
- edges: outputs\stage3\graphs\14113_edges.csv
- edges: outputs\stage3\graphs\08092_edges.csv
- edges: outputs\stage3\graphs\13411_edges.csv
- edges: outputs\stage3\graphs\13987_edges.csv
- edges: outputs\stage3\graphs\04726_edges.csv
- edges: outputs\stage3\graphs\00748_edges.csv
- edges: outputs\stage3\graphs\00298_edges.csv
- edges: outputs\stage3\graphs\08281_edges.csv
- edges: outputs\stage3\graphs\13825_edges.csv
- edges: outputs\stage3\graphs\06958_edges.csv
- overlay: outputs\stage3\graph_overlays\14167_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\13231_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\14113_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\08092_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\13411_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\13987_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\04726_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\00748_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\00298_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\08281_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\13825_graph_overlay.png
- overlay: outputs\stage3\graph_overlays\06958_graph_overlay.png
