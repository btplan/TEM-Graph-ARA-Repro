# Stage 7 Geometry-Sensitive Synthetic Dataset Summary

## Scope
Stage 6b showed that the Stage 5 intensity-based synthetic task suffers from
cross-image brightness domain shift. Stage 7 changes the synthetic task to a
geometry-sensitive synthetic task.

## Method
- Uses only Stage 4 main_train_candidate=true parent graph samples.
- Does not modify 9D intensity features.
- Does not delete nodes, delete edges, or change edge_index.
- Labels are created from coords / rel_coords perturbations while features and
  graph connectivity are preserved.
- This task tests whether spatial coordinates as input can help identify
  geometric distortion in an engineering setting.

## Label Boundary
- geometry_normal, point_distortion_like, and line_distortion_like are synthetic
  geometry labels.
- They are not real vacancy / defect labels.
- This stage cannot claim real TEM defect recognition performance.

## Results
- total_parent_samples: 834
- total_geometry_samples: 2502
- geometry_normal: 834
- point_distortion_like: 834
- line_distortion_like: 834
- train: 1485
- val: 294
- test: 723
- skipped_line_distortion_count: 0
- class_imbalance_warning: none
- feature_unchanged_check_pass: true
- geometry_graph_samples_pkl: outputs/stage7_geometry/geometry_graph_samples.pkl
- geometry_labels_csv: outputs/stage7_geometry/geometry_labels.csv
- geometry_dataset_summary_csv: outputs/stage7_geometry/geometry_dataset_summary.csv
- geometry_examples_html: outputs/stage7_geometry/geometry_examples.html
- geometry_examples_png_status: written

## Guardrails
If a without-coordinates model performs well on this dataset, that suggests
leakage through edge_index or another non-coordinate field and must be diagnosed.
