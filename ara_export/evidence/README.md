# Evidence


## Stage 1 Final Selection - 2026-06-05 14:47:29
- selected_count: 12
- image_ids: 14167, 13231, 14113, 08092, 13411, 13987, 04726, 00748, 00298, 08281, 13825, 06958
- selected_images_csv: outputs/stage1/selected_images.csv
- final_selected_contact_sheet_html: outputs/stage1/final_selected_contact_sheet.html
- stage1_summary_md: outputs/stage1/stage1_summary.md
- selected_raw_images_dir: data/selected_raw/images
- selected_raw_position_dir: data/selected_raw/position
- selected_raw_radius_dir: data/selected_raw/radius
- selected_raw_positionRadius_dir: data/selected_raw/positionRadius
- limitation: graph classification labels are not real manual labels yet.


## Stage 2 Position Centers - 2026-06-05 15:13:41

### Goal
Use TEM ImageNet v1.3 position files as oracle atom centers and prepare standard
center CSV files plus overlay QA for downstream Delaunay graph construction.

### Rationale
This is an engineering substitute for the original paper's multi-scale U-Net
atom localization module. It isolates localization error so graph construction,
graph sample extraction, and later EGNN reproduction can be developed first.

### Results
- processed_images: 12
- warning_or_fail_count: 1
- centers_dir: outputs/stage2/position_centers
- overlays_dir: outputs/stage2/position_overlays
- summary_csv: outputs/stage2/position_centers_summary.csv
- qa_md: outputs/stage2/stage2_position_qa.md
- point_counts: 14167:128, 13231:256, 14113:128, 08092:72, 13411:196, 13987:98, 04726:21, 00748:8, 00298:22, 08281:43, 13825:61, 06958:14

### Label Boundary
Position files are atom center references only. They are not defect / normal /
vacancy graph classification labels. Later graph classification must use weak
labels, synthetic labels, or additional manual graph labels.


## Stage 3 Delaunay Graphs - 2026-06-05 15:45:44

### Goal
Build Delaunay planar atom graphs from Stage 2 position centers for all selected
images while recording graph quality differences.

### Parameters
- edge_ratio: 1.45

### Results
- processed_images: 12
- train_candidate_images: 14167, 13231, 14113, 08092, 13411, 13987, 08281, 13825
- graph_stats_csv: outputs/stage3/graph_stats.csv
- graphs_dir: outputs/stage3/graphs
- overlays_dir: outputs/stage3/graph_overlays
- per_image: 14167:113n/308e/pass, 13231:256n/705e/pass, 14113:128n/351e/pass, 08092:72n/33e/pass, 13411:196n/533e/pass, 13987:98n/265e/pass, 04726:21n/48e/small_graph, 00748:8n/15e/very_small_graph, 00298:22n/25e/small_graph, 08281:43n/106e/pass, 13825:61n/54e/pass, 06958:14n/29e/small_graph

### Label Boundary
This stage generates atom graphs only. It does not create normal / defect /
vacancy labels and does not perform graph sample extraction or model training.

## Stage 3 Backend Evidence - 2026-06-05
- Initial Stage 3 testing found scipy missing from .venv.
- ensurepip and pip install scipy were run successfully.
- Stage 3 unit test passed after scipy installation.
- Stage 3 was rerun after scipy installation.
- Final graph_stats.csv contains no fallback backend notes; final artifacts are
  the scipy.spatial.Delaunay outputs.


## Stage 3 Delaunay Graphs - 2026-06-05 15:49:31

### Goal
Build Delaunay planar atom graphs from Stage 2 position centers for all selected
images while recording graph quality differences.

### Parameters
- edge_ratio: 1.45

### Results
- processed_images: 12
- train_candidate_images: 14167, 13231, 14113, 08092, 13411, 13987, 08281, 13825
- graph_stats_csv: outputs/stage3/graph_stats.csv
- graphs_dir: outputs/stage3/graphs
- overlays_dir: outputs/stage3/graph_overlays
- per_image: 14167:113n/308e/pass, 13231:256n/705e/pass, 14113:128n/351e/pass, 08092:72n/33e/pass, 13411:196n/533e/pass, 13987:98n/265e/pass, 04726:21n/48e/small_graph, 00748:8n/15e/very_small_graph, 00298:22n/25e/small_graph, 08281:43n/106e/pass, 13825:61n/54e/pass, 06958:14n/29e/small_graph

### Label Boundary
This stage generates atom graphs only. It does not create normal / defect /
vacancy labels and does not perform graph sample extraction or model training.


## Stage 2b Position Alignment Diagnostic - 2026-06-05 16:35:52

### Reason
Graph overlays showed red position points that may not sit on atom columns or
lattice points. Stage 3 and later graph/model stages are paused until position
alignment is diagnosed.

### Command
```powershell
.\.venv\Scripts\python.exe scripts\stage2b_position_alignment_diagnostic.py --config configs\stage2b_position_alignment.yaml
```

### Parameters
- seed: 42
- local_radius: 3
- random_points: 512
- transforms: raw_xy, swapped_yx, raw_xy_minus1, swapped_yx_minus1, flip_y, flip_x, swapped_flip_y, swapped_flip_x

### Results
- processed_images: 12
- alignment_scores_csv: outputs/stage2b/alignment_scores.csv
- position_file_preview_csv: outputs/stage2b/position_file_preview.csv
- report_md: outputs/stage2b/stage2b_alignment_report.md
- overlays_dir: outputs/stage2b/alignment_overlays
- recommendations: 14167:swapped_flip_y/candidate_transform, 13231:swapped_yx_minus1/candidate_transform, 14113:raw_xy/candidate_transform, 08092:swapped_yx_minus1/candidate_transform, 13411:swapped_yx/candidate_transform, 13987:swapped_yx/candidate_transform, 04726:swapped_yx_minus1/candidate_transform, 00748:swapped_yx_minus1/candidate_transform, 00298:swapped_yx/candidate_transform, 08281:swapped_yx/candidate_transform, 13825:swapped_yx/candidate_transform, 06958:swapped_yx_minus1/candidate_transform

### Guardrails
Stage 2 centers CSV files were not overwritten. Position files remain atom
center references only and are not graph classification labels. Delaunay graph
construction and graph sample extraction should not continue until coordinate
alignment is confirmed.


## Stage 2b Final Diagnostic Evidence - 2026-06-05

The final Stage 2b evidence is:
- outputs/stage2b/alignment_scores.csv
- outputs/stage2b/position_file_preview.csv
- outputs/stage2b/stage2b_alignment_report.md
- outputs/stage2b/alignment_overlays

Earlier Stage 2b recommendations in this evidence file are superseded by the
current report because the final run uses a shared random background per image
and a score_bright definition based on both local maximum and local mean.

Final recommendation summary:
- swapped_yx_minus1: 13231, 14113, 08092, 13411, 13987, 00748, 00298, 08281, 13825, 06958
- raw_xy_minus1: 14167, 04726

No Stage 2 centers CSV files were overwritten by Stage 2b.


## Stage 2b Position Alignment Diagnostic - 2026-06-05 16:37:52

### Reason
Graph overlays showed red position points that may not sit on atom columns or
lattice points. Stage 3 and later graph/model stages are paused until position
alignment is diagnosed.

### Command
```powershell
.\.venv\Scripts\python.exe scripts\stage2b_position_alignment_diagnostic.py --config configs\stage2b_position_alignment.yaml
```

### Parameters
- seed: 42
- local_radius: 3
- random_points: 512
- transforms: raw_xy, swapped_yx, raw_xy_minus1, swapped_yx_minus1, flip_y, flip_x, swapped_flip_y, swapped_flip_x

### Results
- processed_images: 12
- alignment_scores_csv: outputs/stage2b/alignment_scores.csv
- position_file_preview_csv: outputs/stage2b/position_file_preview.csv
- report_md: outputs/stage2b/stage2b_alignment_report.md
- overlays_dir: outputs/stage2b/alignment_overlays
- recommendations: 14167:raw_xy_minus1/candidate_transform, 13231:raw_xy/candidate_transform, 14113:raw_xy/candidate_transform, 08092:swapped_yx/candidate_transform, 13411:swapped_yx/candidate_transform, 13987:swapped_yx/candidate_transform, 04726:raw_xy/candidate_transform, 00748:swapped_yx/candidate_transform, 00298:swapped_yx/candidate_transform, 08281:raw_xy/candidate_transform, 13825:swapped_yx/candidate_transform, 06958:swapped_yx/candidate_transform

### Guardrails
Stage 2 centers CSV files were not overwritten. Position files remain atom
center references only and are not graph classification labels. Delaunay graph
construction and graph sample extraction should not continue until coordinate
alignment is confirmed.


## Stage 2b Position Alignment Diagnostic - 2026-06-05 16:42:21

### Reason
Graph overlays showed red position points that may not sit on atom columns or
lattice points. Stage 3 and later graph/model stages are paused until position
alignment is diagnosed.

### Command
```powershell
.\.venv\Scripts\python.exe scripts\stage2b_position_alignment_diagnostic.py --config configs\stage2b_position_alignment.yaml
```

### Parameters
- seed: 42
- local_radius: 3
- random_points: 512
- random_background_shared_per_image: true
- transforms: raw_xy, swapped_yx, raw_xy_minus1, swapped_yx_minus1, flip_y, flip_x, swapped_flip_y, swapped_flip_x

### Results
- processed_images: 12
- alignment_scores_csv: outputs/stage2b/alignment_scores.csv
- position_file_preview_csv: outputs/stage2b/position_file_preview.csv
- report_md: outputs/stage2b/stage2b_alignment_report.md
- overlays_dir: outputs/stage2b/alignment_overlays
- recommendations: 14167:raw_xy_minus1/candidate_transform, 13231:swapped_yx_minus1/candidate_transform, 14113:swapped_yx_minus1/candidate_transform, 08092:swapped_yx_minus1/candidate_transform, 13411:swapped_yx_minus1/candidate_transform, 13987:swapped_yx_minus1/candidate_transform, 04726:raw_xy_minus1/candidate_transform, 00748:swapped_yx_minus1/candidate_transform, 00298:swapped_yx_minus1/candidate_transform, 08281:swapped_yx_minus1/candidate_transform, 13825:swapped_yx_minus1/candidate_transform, 06958:swapped_yx_minus1/candidate_transform

### Guardrails
Stage 2 centers CSV files were not overwritten. Position files remain atom
center references only and are not graph classification labels. Delaunay graph
construction and graph sample extraction should not continue until coordinate
alignment is confirmed.


## Stage 2c Corrected Centers - 2026-06-05 17:15:29

### Decision
Stage 2 original raw_xy parsing is incorrect. Stage 2b manual review found the
second overlay interpretation to be most accurate, so all selected images now
use swapped_yx: x = second column, y = first column. No minus1 offset is used.

### Command
```powershell
.\.venv\Scripts\python.exe scripts\stage2c_prepare_corrected_centers.py --config configs\stage2c_corrected_centers.yaml
```

### Results
- processed_images: 12
- transform_name: swapped_yx
- source: tem_imagenet_position_corrected
- corrected_centers_dir: outputs/stage2c/corrected_centers
- corrected_overlays_dir: outputs/stage2c/corrected_overlays
- corrected_summary_csv: outputs/stage2c/corrected_centers_summary.csv
- summary_md: outputs/stage2c/stage2c_summary.md
- point_counts: 14167:128, 13231:256, 14113:128, 08092:72, 13411:196, 13987:98, 04726:21, 00748:8, 00298:22, 08281:43, 13825:61, 06958:14
- out_of_bounds_after_correction: 14167:15oob

### Guardrails
Later Delaunay must use outputs/stage2c/corrected_centers. Previous Stage 3
graph outputs based on raw_xy Stage 2 centers are invalid and must be rerun.
No graph sample extraction, weak labeling, EGNN, ResNet, or model training was
performed in Stage 2c.


## Stage 3 Corrected Delaunay Graphs - 2026-06-05 19:35:25

### Goal
Rebuild Delaunay planar atom graphs from Stage 2c corrected centers, replacing
the invalid raw_xy Stage 3 outputs.

### Parameters
- edge_ratio: 1.45

### Results
- processed_images: 12
- train_candidate_images: 14167, 13231, 14113, 08092, 13411, 13987, 08281, 13825
- graph_stats_csv: outputs/stage3_corrected/graph_stats.csv
- graphs_dir: outputs/stage3_corrected/graphs
- overlays_dir: outputs/stage3_corrected/graph_overlays
- per_image: 14167:113n/308e/pass, 13231:256n/705e/pass, 14113:128n/351e/pass, 08092:72n/33e/pass, 13411:196n/533e/pass, 13987:98n/265e/pass, 04726:21n/48e/small_graph, 00748:8n/15e/very_small_graph, 00298:22n/25e/small_graph, 08281:43n/106e/pass, 13825:61n/54e/pass, 06958:14n/29e/small_graph

### Guardrails
Old outputs/stage3 graphs are invalid because they used raw_xy centers. The
valid downstream graph sample input is outputs/stage3_corrected. This stage did
not create graph classification labels, graph samples, EGNN code, ResNet code,
or training outputs.


## Stage 3c Manual Graph QA - 2026-06-05 20:25:46

### Goal
Apply human graph-topology QA to corrected Stage 3 graph_stats.csv without
rerunning Delaunay or creating downstream graph samples.

### Results
- manual_decisions: 08092:true->false, 13825:true->false
- final_train_candidate_images: 14167, 13231, 14113, 13411, 13987, 08281
- QA_only_or_not_for_main_training_images: 08092, 04726, 00748, 00298, 13825, 06958
- graph_stats_csv: outputs/stage3_corrected/graph_stats.csv
- manual_graph_qa_csv: outputs/stage3_corrected/manual_graph_qa.csv

### Interpretation
08092 and 13825 keep status=pass because position alignment and programmatic
graph construction succeeded. They are manually excluded from the main training
candidate set because their graph topology is not a clear 2D near-neighbor
network.

### Guardrails
This stage did not rerun Delaunay, create graph samples, create weak labels,
write EGNN/ResNet code, or train models. Stage 4 should use train_candidate=true
graphs by default and keep QA-only graphs out of the first main training set.


## Stage 4 Graph Sample Extraction - 2026-06-06 00:02:48

### Goal
Extract hop=2 graph samples from outputs/stage3_corrected corrected Delaunay
graphs, including 9D node grayscale features and relative coordinates.

### Results
- total_samples: 958
- main_train_candidate_samples: 834
- graph_samples_pkl: outputs/stage4/graph_samples/graph_samples.pkl
- graph_samples_meta_csv: outputs/stage4/graph_samples/graph_samples_meta.csv
- graph_samples_summary_csv: outputs/stage4/graph_samples_summary.csv
- examples_html: outputs/stage4/graph_sample_examples.html
- per_image_samples: 14167:113, 13231:256, 14113:128, 08092:0, 13411:196, 13987:98, 04726:21, 00748:8, 00298:22, 08281:43, 13825:59, 06958:14

### Label Boundary
Current graph sample labels are label=unknown and label_source=none. No normal /
defect / vacancy labels are created in this stage, and main_train_candidate is
not a class label.

### Guardrails
Only outputs/stage3_corrected is used. Old outputs/stage3 remains invalid. This
stage did not create weak labels, EGNN/ResNet code, metrics, checkpoints, or
training outputs.


## Stage 5 Synthetic Label Dataset - 2026-06-06 01:49:02

### Goal
Build a synthetic graph classification dataset from Stage 4
main_train_candidate=true samples.

### Results
- total_parent_samples: 834
- total_synthetic_samples: 2502
- label_counts: {'normal': 834, 'point_defect_like': 834, 'line_defect_like': 834}
- split_counts: {'test': 723, 'train': 1485, 'val': 294}
- skipped_line_defect_count: 0
- class_imbalance_warning: none
- synthetic_graph_samples_pkl: outputs/stage5/synthetic_graph_samples.pkl
- synthetic_labels_csv: outputs/stage5/synthetic_labels.csv
- synthetic_dataset_summary_csv: outputs/stage5/synthetic_dataset_summary.csv

### Label Boundary
All labels are synthetic. normal is assumed normal, point_defect_like and
line_defect_like are generated by 9D feature intensity depression. These labels
are not real defect or vacancy ground truth.

### Guardrails
This stage did not run EGNN, ResNet, model training, or metrics. QA-only samples
were not used for the first synthetic training dataset.


## Stage 6 EGNN Synthetic Training - 2026-06-06 02:08:46

### Goal
Train egnn_with_coords on Stage 5 synthetic graph classification labels.

### Results
- use_coords: true
- test_accuracy: 0.66251729
- test_macro_f1: 0.55164185
- n_train: 1485
- n_val: 294
- n_test: 723
- label_sources: ['synthetic_assumed_normal', 'synthetic_intensity_depression_collinear_nodes', 'synthetic_intensity_depression_single_node']

### Label Boundary
Metrics are for synthetic classification only. They are not real TEM defect or
vacancy performance claims.

### Guardrails
This stage did not run ResNet and did not claim original-paper real vacancy F1.

### Generalization Note
The final ablation summary shows near-perfect train/val performance but much
lower test performance, with normal_f1=0.0 for both EGNN variants. This is an
overfitting or cross-image generalization warning for the synthetic pipeline,
not a real defect-recognition conclusion.


## Stage 6 EGNN Synthetic Training - 2026-06-06 02:09:11

### Goal
Train egnn_without_coords on Stage 5 synthetic graph classification labels.

### Results
- use_coords: false
- test_accuracy: 0.63347165
- test_macro_f1: 0.52448538
- n_train: 1485
- n_val: 294
- n_test: 723
- label_sources: ['synthetic_assumed_normal', 'synthetic_intensity_depression_collinear_nodes', 'synthetic_intensity_depression_single_node']

### Label Boundary
Metrics are for synthetic classification only. They are not real TEM defect or
vacancy performance claims.

### Guardrails
This stage did not run ResNet and did not claim original-paper real vacancy F1.


## Stage 6b EGNN Diagnostics - 2026-06-06 02:38:15

### Goal
Diagnose existing EGNN synthetic classification results without retraining.

### Results
- with_coords_test_normal_errors_mostly_predicted_as: point_defect_like
- without_coords_test_normal_errors_mostly_predicted_as: point_defect_like
- test_image_ids: 14113, 14167
- coordinate_gap_macro_f1: 0.02715646

### Interpretation
The current synthetic dataset has cross-image generalization issues. test
normal_f1=0 indicates normal samples are not reliably recognized on the test
images. This is a synthetic pipeline failure mode, not a real defect metric.

### Guardrails
No new model training, ResNet baseline, or Stage 5 data modification was done.


## Stage 7 Geometry-Sensitive Synthetic Dataset - 2026-06-06 03:34:38

### Goal
Build a geometry-sensitive synthetic classification dataset that changes
coords / rel_coords while keeping 9D features unchanged.

### Results
- total_parent_samples: 834
- total_geometry_samples: 2502
- label_counts: {'geometry_normal': 834, 'point_distortion_like': 834, 'line_distortion_like': 834}
- skipped_line_distortion_count: 0
- class_imbalance_warning: none
- feature_unchanged_check_pass: true

### Guardrails
No EGNN training, ResNet baseline, Stage 5 mutation, or real defect claim was
performed.


## Stage 8 Geometry EGNN Training - 2026-06-06 03:43:55

### Goal
Train egnn_with_coords on the Stage 7 geometry-sensitive synthetic graph
classification dataset.

### Results
- use_coords: true
- test_accuracy: 0.33333333
- test_macro_f1: 0.16922548
- n_train: 1485
- n_val: 294
- n_test: 723
- label_sources: ['synthetic_geometry_collinear_node_distortion', 'synthetic_geometry_original', 'synthetic_geometry_single_node_displacement']
- feature_unchanged_check_pass: true
- edge_index_unchanged_check_pass: true

### Label Boundary
Metrics are for geometry-sensitive synthetic labels only. They are not real TEM
defect or vacancy performance claims.


## Export Evidence Packaging Notes

This export includes selected metrics and representative figures only. It does
not include the full TEM ImageNet v1.3 dataset.

### Metrics Included

- `metrics/selected_images.csv`
- `metrics/graph_samples_summary.csv`
- `metrics/synthetic_dataset_summary.csv`
- `metrics/egnn_ablation_summary.csv`
- `metrics/per_image_metrics.csv`
- `metrics/geometry_dataset_summary.csv`
- `metrics/geometry_egnn_ablation_summary.csv`
- `metrics/enhanced_geometry_egnn_ablation_summary.csv`
- `metrics/geometry_stats_baseline_metrics.csv`

### Representative Figures Included

- corrected center overlay example: `figures/14167_corrected_overlay.png`
- corrected graph overlay example: `figures/14167_graph_overlay.png`
- graph sample examples: `figures/graph_sample_examples.png`
- synthetic intensity examples: `figures/synthetic_examples.png`
- synthetic geometry examples: `figures/geometry_examples.png`
- Stage 6 normal failure examples: `figures/normal_failure_cases.png`
- confusion matrices for Stage 6, Stage 8, and Stage 8b
- ablation barplots and training curves for Stage 6, Stage 8, and Stage 8b

### Missing Evidence Record

See `missing_evidence.md`. At packaging time, no missing evidence was found from
the representative export list.

### Guardrails
This stage did not run ResNet and did not claim original-paper real MoS2
vacancy-line performance.


## Stage 8 Geometry EGNN Training - 2026-06-06 03:44:25

### Goal
Train egnn_without_coords on the Stage 7 geometry-sensitive synthetic graph
classification dataset.

### Results
- use_coords: false
- test_accuracy: 0.33333333
- test_macro_f1: 0.16666667
- n_train: 1485
- n_val: 294
- n_test: 723
- label_sources: ['synthetic_geometry_collinear_node_distortion', 'synthetic_geometry_original', 'synthetic_geometry_single_node_displacement']
- feature_unchanged_check_pass: true
- edge_index_unchanged_check_pass: true

### Label Boundary
Metrics are for geometry-sensitive synthetic labels only. They are not real TEM
defect or vacancy performance claims.

### Guardrails
This stage did not run ResNet and did not claim original-paper real MoS2
vacancy-line performance.


## Stage 8b Geometry Diagnostics - 2026-06-06 14:21:01

### Goal
Diagnose whether Stage 7 geometry labels are separable by geometry statistics
and prepare enhanced coordinate-injection EGNN comparison.

### Results
- status: diagnostics_only
- geometry_statistics_best_test_macro_f1: 0.89858714

### Interpretation Boundary
Stage 8 random-level performance does not prove coordinates are useless. It
only motivates diagnosing task separability and coordinate injection strength.

### Guardrails
No ResNet baseline, Stage 7 data mutation, or real defect/vacancy claim was
made.


## Stage 8b Enhanced Geometry EGNN - 2026-06-06 14:22:16

### Goal
Train enhanced_egnn_with_coords as a Stage 8b diagnostic of coordinate injection
strength.

### Results
- use_coords: true
- test_accuracy: 1.00000000
- test_macro_f1: 1.00000000
- n_train: 1485
- n_val: 294
- n_test: 723

### Guardrails
This is a synthetic geometry diagnostic only. It is not a ResNet baseline and
does not claim real defect/vacancy performance.


## Stage 9 Reproduction Report and ARA Trace - 2026-06-06

### Evidence Added
- Full interim report: reports/stage9_reproduction_report.md.
- Short advisor-facing report: reports/stage9_reproduction_report_short.md.
- Report index: reports/REPORT_INDEX.md.
- Failure registry: ara/FAILURE_REGISTRY.md and ara/failure_registry.csv.
- Current valid / invalidated pipeline trace: ara/REPRODUCTION_TRACE.md.

### Evidence Boundary
All current classification labels are synthetic. The reports explicitly reject
claims of real TEM defect recognition, real vacancy labels, real vacancy-line
labels, and original-paper MoS2 vacancy F1 reproduction.


## Stage 8b Enhanced Geometry EGNN - 2026-06-06 14:23:11

### Goal
Train enhanced_egnn_without_coords as a Stage 8b diagnostic of coordinate injection
strength.

### Results
- use_coords: false
- test_accuracy: 0.33333333
- test_macro_f1: 0.16666667
- n_train: 1485
- n_val: 294
- n_test: 723

### Guardrails
This is a synthetic geometry diagnostic only. It is not a ResNet baseline and
does not claim real defect/vacancy performance.
