# Stage 5 Synthetic Label Dataset Summary

## Scope
This stage builds a synthetic classification dataset from Stage 4 graph samples.
It does not run EGNN, train models, compute metrics, or create real defect
ground truth labels.

## Label Boundary
- There are no real normal / defect / vacancy expert labels in the current
  project.
- This stage constructs a synthetic classification dataset.
- normal means synthetic_assumed_normal and is not expert-confirmed true normal.
- point_defect_like and line_defect_like are created by depressing node 9D
  grayscale features.
- The dataset can validate EGNN training code, coordinate inputs, graph
  pipeline wiring, and ablation flow.
- It cannot claim reproduction of real MoS2 vacancy classification F1.
- Real defect images and expert/manual labels are required to approach the
  original paper's defect-recognition claims.

## Method
- Parent samples: only main_train_candidate=true graph samples by default.
- normal: copy parent sample without feature changes.
- point_defect_like: depress center node 9D feature by defect_intensity_scale.
- line_defect_like: depress at least 3 near-collinear nodes including the center
  when such nodes are found; otherwise skip that line synthesis.
- Split is inherited from each parent sample, so all synthetic versions of one
  parent remain in the same split.

## Results
- total_parent_samples: 834
- total_synthetic_samples: 2502
- normal: 834
- point_defect_like: 834
- line_defect_like: 834
- train: 1485
- val: 294
- test: 723
- skipped_line_defect_count: 0
- class_imbalance_warning: none
- QA_only_reference_examples_not_used_for_synthetic_dataset: 04726_n000001_h2, 04726_n000002_h2, 04726_n000003_h2
- synthetic_graph_samples_pkl: outputs/stage5/synthetic_graph_samples.pkl
- synthetic_labels_csv: outputs/stage5/synthetic_labels.csv
- synthetic_dataset_summary_csv: outputs/stage5/synthetic_dataset_summary.csv
- synthetic_examples_html: outputs/stage5/synthetic_examples.html
- synthetic_examples_png_status: written

## Stage 4 Input Check
- stage4_summary_rows: 12
- stage4_meta_rows: 958

## Guardrails
Do not treat synthetic labels as real vacancy / defect ground truth. Do not
claim real defect-recognition performance from this dataset.
