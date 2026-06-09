# Stage 3 Corrected Delaunay Graph Summary

## Scope
This summary describes the corrected Stage 3 Delaunay atom graphs and the Stage
3c manual graph-topology QA updates.

## Input Correction
- This stage uses Stage 2c corrected centers only.
- Old Stage 3 outputs were based on incorrect raw_xy coordinates and are invalid.
- The current corrected Delaunay graphs are the valid inputs for later graph
  sample extraction.
- This stage only generates atom graphs. It does not generate normal / defect /
  vacancy classification labels.

## Manual Graph QA
- Stage 3c did not rerun Delaunay and did not modify nodes, edges, or overlays.
- 08092 keeps status=pass because position alignment and graph execution are not
  failures, but train_candidate=false because the topology is pairwise/sparse.
- 13825 keeps status=pass because graph execution succeeded, but
  train_candidate=false because the topology is chain-like / row-only.
- QA-only images can be used for visual checks or failure-case documentation,
  not as the first main EGNN training graph set.

## Results
- processed_images: 12
- pass_graphs: 8
- train_candidate_graphs_after_manual_QA: 6
- train_candidate_image_ids: 14167, 13231, 14113, 13411, 13987, 08281
- QA_only_or_not_for_main_training_image_ids: 08092, 04726, 00748, 00298, 13825, 06958
- graph_stats_csv: outputs/stage3_corrected/graph_stats.csv
- manual_graph_qa_csv: outputs/stage3_corrected/manual_graph_qa.csv

## Per-Image Stats
| image_id | n_nodes | n_edges | status | train_candidate | notes |
| --- | ---: | ---: | --- | --- | --- |
| 14167 | 113 | 308 | pass | true | input_stage2c_corrected_centers;removed_out_of_bounds:15 |
| 13231 | 256 | 705 | pass | true | input_stage2c_corrected_centers |
| 14113 | 128 | 351 | pass | true | input_stage2c_corrected_centers |
| 08092 | 72 | 33 | pass | false | input_stage2c_corrected_centers;position_alignment_ok_but_graph_is_pairwise_or_sparse;no_clear_2d_neighbor_graph;keep_for_QA_or_failure_case;not_for_main_training |
| 13411 | 196 | 533 | pass | true | input_stage2c_corrected_centers |
| 13987 | 98 | 265 | pass | true | input_stage2c_corrected_centers |
| 04726 | 21 | 48 | small_graph | false | input_stage2c_corrected_centers;retained_for_QA_not_primary_training |
| 00748 | 8 | 15 | very_small_graph | false | input_stage2c_corrected_centers;retained_for_QA_not_primary_training |
| 00298 | 22 | 25 | small_graph | false | input_stage2c_corrected_centers;retained_for_QA_not_primary_training |
| 08281 | 43 | 106 | pass | true | input_stage2c_corrected_centers |
| 13825 | 61 | 54 | pass | false | input_stage2c_corrected_centers;position_alignment_ok_but_graph_is_chain_like;row_only_edges;keep_for_QA_or_failure_case;not_for_main_training |
| 06958 | 14 | 29 | small_graph | false | input_stage2c_corrected_centers;retained_for_QA_not_primary_training |

## Manual QA Decisions
| image_id | position_alignment_ok | graph_topology_ok | before | after | decision | notes |
| --- | --- | --- | --- | --- | --- | --- |
| 08092 | true | false | true | false | keep_for_QA_not_main_training | position_alignment_ok_but_graph_is_pairwise_or_sparse; no_clear_2d_neighbor_graph; keep_for_QA_or_failure_case; not_for_main_training |
| 13825 | true | false | true | false | keep_for_QA_not_main_training | position_alignment_ok_but_graph_is_chain_like; row_only_edges; keep_for_QA_or_failure_case; not_for_main_training |

## Guardrails
- Stage 4 graph sample extraction may proceed only from the corrected Stage 3
  outputs after applying graph_stats.csv train_candidate filtering.
- The main Stage 4 flow should default to train_candidate=true images.
- This QA step still does not create weak labels, graph labels, EGNN code,
  ResNet code, or training outputs.
