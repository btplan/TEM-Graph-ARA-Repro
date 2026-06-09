# egnn-defect-classification

## Purpose
Document the later EGNN and baseline classification experiments.

## Inputs
- reviewed graph samples
- node 9D grayscale features
- relative coordinates
- weak labels explicitly marked as weak labels
- configs/*.yaml

## Outputs
- model checkpoints
- metrics CSV/JSON
- confusion matrices
- prediction overlays

## Rules
- Compare EGNN with coordinates, EGNN without coordinates, and ResNet patch
  baseline only after Stage 1 through graph sample generation are complete.
- Do not claim weak-label metrics as ground-truth defect performance.


## Stage 4 Graph Samples Available
- graph_samples.pkl is now available at outputs/stage4/graph_samples/graph_samples.pkl.
- Each sample includes 9D node features, absolute coordinates, relative
  coordinates, edge_index, center node index, split, and main_train_candidate.
- Labels remain label=unknown and label_source=none.
- EGNN, ResNet, weak-label construction, metrics, and training are still pending
  and must not treat these unknown labels as ground truth.


## Stage 5 Synthetic Labels Available
- Config: configs/stage5_synthetic_labels.yaml.
- Script: scripts/stage5_build_synthetic_labels.py.
- Input: outputs/stage4/graph_samples/graph_samples.pkl.
- Output: outputs/stage5/synthetic_graph_samples.pkl.
- Labels: normal, point_defect_like, line_defect_like.
- label_source is preserved for every sample and marks all labels as synthetic.
- This dataset is suitable for engineering validation of EGNN training,
  coordinate/no-coordinate ablation, and graph pipeline wiring.
- It is not evidence of real vacancy / defect detection performance.


## Stage 6 EGNN Synthetic Training
- Config: configs/stage6_egnn_train.yaml.
- Script: scripts/stage6_train_egnn.py.
- Model: egnn_with_coords.
- use_coords: true.
- Test accuracy: 0.66251729.
- Test macro F1: 0.55164185.
- Metrics are synthetic-label engineering results only, not real defect
  ground-truth performance.


## Stage 6 EGNN Synthetic Training
- Config: configs/stage6_egnn_train.yaml.
- Script: scripts/stage6_train_egnn.py.
- Model: egnn_without_coords.
- use_coords: false.
- Test accuracy: 0.63347165.
- Test macro F1: 0.52448538.
- Metrics are synthetic-label engineering results only, not real defect
  ground-truth performance.
- Observed risk: train/val performance is near perfect but test normal_f1 is
  0.0 for both ablations, so current synthetic task has a cross-image
  generalization problem.


## Stage 6b EGNN Diagnostics
- Config: configs/stage6b_egnn_diagnostics.yaml.
- Script: scripts/stage6b_diagnose_egnn_results.py.
- No new training was performed.
- normal_f1=0 is diagnosed as test normal samples being mostly predicted as
  point_defect_like for the with-coordinate
  model.
- Current coordinate ablation is not decisive because labels are dominated by
  feature intensity depression rather than geometry.


## Stage 7 Geometry-Sensitive Synthetic Labels
- Config: configs/stage7_geometry_sensitive_labels.yaml.
- Script: scripts/stage7_build_geometry_sensitive_labels.py.
- Output: outputs/stage7_geometry/geometry_graph_samples.pkl.
- Features and edge_index are preserved from parent samples.
- Labels are generated from coordinate perturbations and use
  synthetic_geometry_* label_source values.
- This dataset is prepared for a later coordinate / no-coordinate EGNN
  ablation; it is not a real defect dataset.


## Stage 8 Geometry EGNN Coordinate Ablation
- Config: configs/stage8_geometry_egnn_train.yaml.
- Script: scripts/stage8_train_geometry_egnn.py.
- Model: egnn_with_coords.
- use_coords: true.
- Test accuracy: 0.33333333.
- Test macro F1: 0.16922548.
- without_coords still uses edge_index topology but not rel_coords or
  squared_distance.
- Metrics are geometry-sensitive synthetic-label engineering results only, not
  real defect ground-truth performance.


## Stage 8 Geometry EGNN Coordinate Ablation
- Config: configs/stage8_geometry_egnn_train.yaml.
- Script: scripts/stage8_train_geometry_egnn.py.
- Model: egnn_without_coords.
- use_coords: false.
- Test accuracy: 0.33333333.
- Test macro F1: 0.16666667.
- without_coords still uses edge_index topology but not rel_coords or
  squared_distance.
- Metrics are geometry-sensitive synthetic-label engineering results only, not
  real defect ground-truth performance.


## Stage 8 Failure Conclusion and Stage 8b Preparation
- Stage 8 used the Stage 7 geometry-sensitive synthetic dataset to retrain EGNN
  with and without coordinates.
- Both models stayed close to random-level performance:
  with_coords test_accuracy=0.33333333 and test_macro_f1=0.16922548;
  without_coords test_accuracy=0.33333333 and test_macro_f1=0.16666667.
- Loss stayed near loss ~= log(3) and accuracy stayed near 1/3, so the observed
  failure is closer to underfitting / non-learning than typical overfitting.
- This result cannot support the claim that coordinates are useless. It only
  shows that the current EGNN-like coordinate injection or the current
  geometry-sensitive synthetic task design is insufficient.
- Stage 8b should diagnose whether the geometry task is not separable, or
  whether the EGNN-like coordinate pathway is too weak.
- Do not train a new model, run ResNet, or create a full failure registry before
  that focused Stage 8b diagnostic.


## Stage 8b Geometry Diagnostics
- Config: configs/stage8b_geometry_diagnostics.yaml.
- Script: scripts/stage8b_geometry_diagnostics.py.
- Uses geometry statistics only for the sklearn baseline; 9D intensity features
  are not used.
- Best geometry-statistics baseline test macro F1:
  0.89858714.
- This diagnostic separates geometry-task learnability from EGNN coordinate
  injection strength.


## Stage 8b Enhanced Geometry EGNN
- Config: configs/stage8b_geometry_diagnostics.yaml.
- Script: scripts/stage8b_train_enhanced_geometry_egnn.py.
- Model: enhanced_egnn_with_coords.
- use_coords: true.
- Test accuracy: 1.00000000.
- Test macro F1: 1.00000000.
- with_coords explicitly uses dx, dy, distance, squared_distance, and rel_coords;
  without_coords uses only 9D features and edge_index.


## Known Failure Modes and Fixes
- Failure mode: intensity-based synthetic labels can create image-domain shift
  where test normal samples are darker/brighter than train normal samples.
- Fix: run per-split and per-image feature diagnostics before interpreting
  metrics.
- Failure mode: synthetic label metrics can be mistaken for real defect
  performance.
- Fix: preserve label_source and explicitly state synthetic-only boundaries in
  metrics, reports, and claims.
- Failure mode: original EGNN-like coordinate injection using only squared
  distance can fail to learn geometry labels.
- Fix: diagnose task separability with geometry statistics and use enhanced
  coordinate inputs for engineering coordinate-pathway validation.
- Failure mode: enhanced with_coords can solve a synthetic geometry task too
  easily.
- Fix: report it as coordinate-pathway evidence only, not real TEM defect
  recognition.


## Stage 8b Enhanced Geometry EGNN
- Config: configs/stage8b_geometry_diagnostics.yaml.
- Script: scripts/stage8b_train_enhanced_geometry_egnn.py.
- Model: enhanced_egnn_without_coords.
- use_coords: false.
- Test accuracy: 0.33333333.
- Test macro F1: 0.16666667.
- with_coords explicitly uses dx, dy, distance, squared_distance, and rel_coords;
  without_coords uses only 9D features and edge_index.
