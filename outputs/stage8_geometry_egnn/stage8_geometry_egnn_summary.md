# Stage 8 Geometry EGNN Coordinate Ablation Summary

## Scope
Stage 8 uses the Stage 7 geometry-sensitive synthetic dataset to retrain
pure PyTorch EGNN-like classifiers with and without coordinate input.

## Dataset Boundary
- Stage 7 geometry-sensitive synthetic dataset is the only training input.
- 9D features in synthetic variants are preserved from parent graph samples.
- Labels are generated from coordinate perturbations, not real TEM defects.
- This result cannot represent real TEM defect / vacancy recognition
  performance.

## Coordinate Ablation Boundary
- with_coords uses features plus rel_coords and squared pairwise distance in
  edge messages.
- without_coords still uses edge_index topology for graph message passing.
- without_coords cannot use rel_coords or squared_distance.
- The with/without gap is an engineering check of the coordinate pathway.

## Dataset Checks
- n_samples: 2502
- n_parents: 834
- label_counts: {'geometry_normal': 834, 'point_distortion_like': 834, 'line_distortion_like': 834}
- split_counts: {'test': 723, 'train': 1485, 'val': 294}
- feature_unchanged_check_pass: true
- edge_index_unchanged_check_pass: true
- node_edge_leakage_possible: false
- min_variants_per_parent: 3

## Ablation Results
| model_name | use_coords | test_accuracy | test_macro_f1 | geometry_normal_f1 | point_distortion_like_f1 | line_distortion_like_f1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| egnn_with_coords | true | 0.33333333 | 0.16922548 | 0.00819672 | 0.49947971 | 0.00000000 |
| egnn_without_coords | false | 0.33333333 | 0.16666667 | 0.00000000 | 0.00000000 | 0.50000000 |

## Diagnostic Notes
- with_coords_minus_without_coords_macro_f1: 0.00255881
- high_without_coords_diagnostic: without_coords is not high by the 0.80 macro_f1 diagnostic threshold.
- low_performance_diagnostic: both models are near chance; this indicates underfitting or an insufficiently separable geometry task under the current EGNN-like architecture, not successful coordinate validation.
- If with_coords is clearly better, this synthetic task created a
  coordinate-sensitive engineering scenario.
- If the gap is small, continue checking topology leakage, task ease, feature
  invariance, parent split leakage, and n_nodes / n_edges label leakage.

## Outputs
- ablation_summary_csv: outputs/stage8_geometry_egnn/geometry_egnn_ablation_summary.csv
- training_curves_png: outputs/stage8_geometry_egnn/geometry_egnn_training_curves.png
- ablation_barplot_png: outputs/stage8_geometry_egnn/geometry_egnn_ablation_barplot.png
- summary_md: outputs/stage8_geometry_egnn/stage8_geometry_egnn_summary.md

## Guardrails
This stage did not run ResNet and did not make real defect / vacancy claims.
