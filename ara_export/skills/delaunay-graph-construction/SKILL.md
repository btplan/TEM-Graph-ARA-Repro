# delaunay-graph-construction

## Purpose
Document construction of planar Delaunay atom graphs from localized atom points.

## Inputs
- configs/*.yaml
- selected_images.csv
- Stage 2c corrected atom center CSV files
- selected TEM image files for overlays

## Outputs
- graph node CSV files
- graph edge CSV files
- graph overlays
- graph_stats.csv
- stage summary markdown

## Rules
- Keep graph generation deterministic with seed 42 where random choices exist.
- Use only Stage 2c corrected centers for the valid downstream graph workflow.
- Do not use old outputs/stage3 as downstream evidence; those graphs were based
  on incorrect raw_xy coordinates.
- Record graph parameters, failures, out-of-bounds filtering, and training
  candidate flags in ara/EXPLORATION_LOG.md.
- This stage creates atom graphs only. It does not create graph labels, graph
  samples, weak labels, EGNN code, ResNet code, or training outputs.

## Stage 3 Corrected Delaunay Graphs
- Config: configs/stage3_corrected_delaunay_graph.yaml.
- Script: scripts/stage3_corrected_build_delaunay_graphs.py.
- Module: src/tem_graph_ara/stage3_corrected_delaunay_graphs.py.
- Input centers: outputs/stage2c/corrected_centers.
- Outputs: outputs/stage3_corrected/graphs,
  outputs/stage3_corrected/graph_overlays,
  outputs/stage3_corrected/graph_stats.csv, and
  outputs/stage3_corrected/stage3_corrected_summary.md.
- In-bounds corrected centers become graph nodes; out-of-bounds centers are
  filtered only during graph construction.
- SciPy Delaunay generates raw candidate edges.
- Edges longer than median_nn_distance * edge_ratio are removed.
- graph_stats.csv records n_nodes, n_edges, status, train_candidate, and notes.
- Downstream graph sample extraction must use outputs/stage3_corrected, not
  outputs/stage3.


## Stage 3c Manual Graph QA
- Config: configs/stage3c_manual_graph_qa.yaml.
- Script: scripts/stage3c_manual_graph_qa.py.
- Input: outputs/stage3_corrected/graph_stats.csv.
- Outputs: outputs/stage3_corrected/manual_graph_qa.csv and updated
  outputs/stage3_corrected/graph_stats.csv.
- Manual QA can set train_candidate=false while preserving status=pass when the
  graph was generated successfully but the topology is unsuitable for main
  training.
- 08092 is retained as QA/failure-case evidence because the corrected positions
  align, but the graph is pairwise or sparse rather than a clear 2D neighbor
  network.
- 13825 is retained as QA/failure-case evidence because the corrected positions
  align, but the graph is chain-like / row-only.
- Stage 4 should default to final train_candidate=true graph IDs:
  14167, 13231, 14113, 13411, 13987, 08281.


## Stage 4 Graph Sample Extraction
- Config: configs/stage4_graph_samples.yaml.
- Script: scripts/stage4_extract_graph_samples.py.
- Inputs: outputs/stage3_corrected/graph_stats.csv and
  outputs/stage3_corrected/graphs.
- Old outputs/stage3 is not used.
- Samples are centered on atom graph nodes and use hop=2 neighborhoods by
  default.
- main_train_candidate is inherited from graph_stats.csv and is a data-quality
  flag, not a label.


## Known Failure Modes and Fixes
- Failure mode: Delaunay graphs built from incorrect raw_xy centers are
  invalid even if scripts complete.
- Fix: use only Stage 2c corrected centers for the current valid graph chain.
- Failure mode: graph execution can pass while topology is unsuitable for main
  training.
- Fix: retain status=pass but manually set train_candidate=false when overlays
  show sparse, pairwise, chain-like, or row-only graph topology.
- Failure mode: low-node graphs can still be useful for QA but poor for main
  training.
- Fix: keep outputs and record train_candidate=false instead of deleting them.
