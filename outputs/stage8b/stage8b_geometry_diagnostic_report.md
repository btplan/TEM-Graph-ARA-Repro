# Stage 8b Geometry Statistics Diagnostic Report

## Scope
This diagnostic uses only geometry statistics computed from rel_coords and
edge_index. It does not use 9D intensity features and does not modify Stage 7
data.

## Dataset
- n_samples: 2502
- label_counts: {'geometry_normal': 834, 'point_distortion_like': 834, 'line_distortion_like': 834}
- split_counts: {'test': 723, 'train': 1485, 'val': 294}

## Geometry Separability
- best_statistics_baseline_model: RandomForest
- best_statistics_baseline_test_macro_f1: 0.89858714
- interpretation: geometry statistics baseline is clearly above random, so Stage 7 contains a learnable geometry signal.

## Stage 8 Reference
- egnn_with_coords: test_macro_f1=0.16922548, test_accuracy=0.33333333
- egnn_without_coords: test_macro_f1=0.16666667, test_accuracy=0.33333333

## Required Answers
- If geometry_normal / point_distortion_like / line_distortion_like are
  separable by these statistics, then the original Stage 8 EGNN coordinate
  injection is likely too weak.
- If they are not separable, Stage 7 perturbation strength or task design needs
  revision.
- These are synthetic geometry labels only, not real TEM defect labels.
