# Exploration Log

## Stage 1 - 2026-06-05

### Goal
Create project scaffold, configuration, TEM ImageNet v1.3 audit script,
candidate image selection output schema, contact sheet preview, manual review
template, and ARA documentation skeleton.

### Confirmed Local Context
- papers contains the main paper PDF and supporting information PDF.
- data/external/TEM-ImageNet-v1.3 exists.
- data/external/TEM-ImageNet-v1.3/image contains PNG files based on a prior
  successful directory sample.
- data/labels contains empty placeholder CSV files.
- data/selected_raw and data/processed were observed empty during initial
  inspection.
- The current folder was not a git repository during initial inspection.

### Commands Attempted
- .\.venv\Scripts\python.exe -m py_compile src\tem_graph_ara\stage1_data_audit.py scripts\stage1_data_audit.py tests\test_stage1_data_audit.py
- .\.venv\Scripts\python.exe -m unittest tests.test_stage1_data_audit -v
- .\.venv\Scripts\python.exe scripts\stage1_data_audit.py --config configs\stage1_tem_imagenet.yaml

### Results
- Python compile check passed.
- Unit test execution failed before test output because the managed sandbox
  reported "windows sandbox: setup refresh failed with status exit code: 1".
- Stage 1 data audit execution failed for the same sandbox setup reason.
- Two non-sandbox approval attempts for the Stage 1 data audit command timed
  out, so real dataset outputs were not generated in this run.

### Failure Handling
No output success is claimed for dataset_inventory.csv, manifest.csv,
selected_images_candidates.csv, manual_review_template.csv, or contact sheet
files until the Stage 1 script is actually run and checked.

### Parameters
- seed: 42
- config: configs/stage1_tem_imagenet.yaml
- candidate_count: 12
- candidate policy: review candidates only, not final selected training images

### Next Step
Run the Stage 1 command in a VS Code terminal or after execution approval:

```powershell
.\.venv\Scripts\python.exe scripts\stage1_data_audit.py --config configs\stage1_tem_imagenet.yaml
```

Then inspect outputs/stage1/contact_sheet.html and
outputs/stage1/manual_review_template.csv before creating selected_images.csv.

### Post-Scaffold Check
- configs/stage1_tem_imagenet.yaml exists.
- scripts/stage1_data_audit.py exists.
- src/tem_graph_ara/stage1_data_audit.py exists and compiled.
- ara/SPEC.md exists.
- ara/TASK_GRAPH.yaml exists.
- all required ara/SKILLS/*/SKILL.md paths exist.
- outputs/stage1 exists with README.md only.
- selected_images.csv was not created.

## Stage 1 Human-Run Output Check - 2026-06-05

### User-Run Command
```powershell
.\.venv\Scripts\python.exe scripts\stage1_data_audit.py --config configs\stage1_tem_imagenet.yaml
```

### Generated Files Observed
- outputs/stage1/dataset_inventory.csv
- outputs/stage1/manifest.csv
- outputs/stage1/selected_images_candidates.csv
- outputs/stage1/manual_review_template.csv
- outputs/stage1/contact_sheet.html
- outputs/stage1/thumbnails/

### Output Summary
- dataset_inventory.csv shows TEM ImageNet v1.3 has 14364 image files and
  matching 14364-file companion directories for position, params, radius, and
  positionRadius.
- manifest.csv records 14364 image rows.
- selected_images_candidates.csv records 12 candidate rows.
- manual_review_template.csv records 12 pending manual-review rows.
- contact_sheet.html contains the 12 candidate image previews.
- contact_sheet.png was not generated because Pillow is not installed in the
  active environment; thumbnail_mode recorded by the script is
  html_fallback_no_pillow: ModuleNotFoundError.

### Candidate IDs
00005, 02269, 05900, 09435, 06041, 02461, 06510, 13158, 12526, 07674,
13887, 06927.

### Review Notes
- All 12 candidates remain is_final_selected=false.
- All 12 manual review rows remain reviewer_decision=pending and
  include_in_stage2=pending.
- All observed candidate images are 256x256, so diversity is currently based
  on file-size/content proxy rather than image dimensions.
- No selected_images.csv was created during this check.

### Next Step
Human reviewer should inspect outputs/stage1/contact_sheet.html and edit
outputs/stage1/manual_review_template.csv. Stage 2 should start only after a
final selected_images.csv is created from the approved review decisions.

## Stage 1 v2 Final Check - 2026-06-05

### Reason
The v1 candidate set contained multiple images where independent atom columns
were not visually separable, lattice structure was unclear, noise texture
dominated, or blur made the image unsuitable for first-round graph
reproduction.

### Changes
- Added configs/stage1_tem_imagenet_v2.yaml.
- Added scripts/stage1_rescreen_candidates.py.
- Added src/tem_graph_ara/stage1_rescreen_candidates.py.
- Added tests/test_stage1_rescreen_candidates.py.
- v2 scoring uses companion availability, minimum position point count,
  position-local atom contrast/SNR, global contrast, a noise-to-contrast
  penalty, and perceptual-hash diversity filtering.
- Fixed position overlay generation to retain position_path, radius_path, and
  positionRadius_path in v2 candidate rows.

### Commands
```powershell
.\.venv\Scripts\python.exe -m py_compile src\tem_graph_ara\stage1_rescreen_candidates.py scripts\stage1_rescreen_candidates.py tests\test_stage1_rescreen_candidates.py
.\.venv\Scripts\python.exe -m unittest tests.test_stage1_rescreen_candidates -v
.\.venv\Scripts\python.exe scripts\stage1_rescreen_candidates.py --config configs\stage1_tem_imagenet_v2.yaml
```

### Results
- py_compile passed.
- unittest passed: 1 test, OK.
- manifest_rows: 14364.
- scored_rows: 2400.
- candidate_rows: 12.
- outputs/stage1/selected_images_candidates_v2.csv generated.
- outputs/stage1/manual_review_template_v2.csv generated.
- outputs/stage1/contact_sheet_v2.html generated.
- outputs/stage1/position_overlay_contact_sheet_v2.html generated with SVG
  position circles.
- outputs/stage1/candidate_quality_scores_v2.csv generated as supporting
  scoring evidence.

### v2 Candidate IDs
14167, 13231, 14113, 08092, 13411, 13987, 04726, 00748, 00298, 08281,
13825, 06958.

### Guardrails
- selected_images.csv was not created.
- All v2 candidate rows keep is_final_selected=false.
- All v2 manual review rows keep reviewer_decision=pending and
  include_in_stage2=pending.
- Position overlays are review aids, not ground truth.
- No model code, training, EGNN, or ResNet work was performed in this stage.

### Manual Review Notes
The v2 set is visibly clearer than v1 in spot checks. Candidate 06958 is more
blurred than the highest-ranked images but still has visible atom/lattice
structure; review it carefully in the overlay sheet before approving Stage 2.


## Stage 1 Run - 2026-06-05 13:49:24

### Goal
Create project scaffold, scan TEM ImageNet v1.3, generate dataset inventory,
manifest, candidate image list, preview contact sheet, and manual review
template.

### Parameters
- seed: 42
- dataset_root: data/external/TEM-ImageNet-v1.3
- candidate_count_requested: 12

### Results
- manifest_rows: 14364
- candidate_rows: 12
- contact_sheet_html: outputs\stage1\contact_sheet.html
- contact_sheet_png: 
- thumbnail_mode: html_fallback_no_pillow: ModuleNotFoundError

### Interpretation
Candidates are proposed for manual review only. They are not final selected
training images.

### Next Step
Human reviewer should inspect manual_review_template.csv and contact sheet,
then approve or edit the final selected image list before Stage 2.


## Stage 1 Run - 2026-06-05 13:51:47

### Goal
Create project scaffold, scan TEM ImageNet v1.3, generate dataset inventory,
manifest, candidate image list, preview contact sheet, and manual review
template.

### Parameters
- seed: 42
- dataset_root: data/external/TEM-ImageNet-v1.3
- candidate_count_requested: 12

### Results
- manifest_rows: 14364
- candidate_rows: 12
- contact_sheet_html: outputs\stage1\contact_sheet.html
- contact_sheet_png: 
- thumbnail_mode: html_fallback_no_pillow: ModuleNotFoundError

### Interpretation
Candidates are proposed for manual review only. They are not final selected
training images.

### Next Step
Human reviewer should inspect manual_review_template.csv and contact sheet,
then approve or edit the final selected image list before Stage 2.


## Stage 1 v2 Candidate Re-Screen - 2026-06-05 14:18:03

### Reason
The first candidate set contained multiple images where atom columns were not
visually separable, lattice structure was unclear, or noise/blur dominated. Such
images are not suitable as first-round graph reproduction data.

### Command
```powershell
.\.venv\Scripts\python.exe scripts\stage1_rescreen_candidates.py --config configs\stage1_tem_imagenet_v2.yaml
```

### Parameters
- seed: 42
- candidate_count: 12
- min_position_points: 6
- max_quality_scored_images: 2400

### Results
- manifest_rows: 14364
- scored_rows: 2400
- candidate_rows: 12
- selected_images_candidates_v2.csv generated for manual review only.
- manual_review_template_v2.csv generated with pending review decisions.
- contact_sheet_v2.html generated.
- position_overlay_contact_sheet_v2.html generated.

### Guardrails
No selected_images.csv is generated by this v2 rescreen. Weak labels and
position overlays are review aids, not ground truth.


## Stage 1 v2 Candidate Re-Screen - 2026-06-05 14:19:50

### Reason
The first candidate set contained multiple images where atom columns were not
visually separable, lattice structure was unclear, or noise/blur dominated. Such
images are not suitable as first-round graph reproduction data.

### Command
```powershell
.\.venv\Scripts\python.exe scripts\stage1_rescreen_candidates.py --config configs\stage1_tem_imagenet_v2.yaml
```

### Parameters
- seed: 42
- candidate_count: 12
- min_position_points: 6
- max_quality_scored_images: 2400

### Results
- manifest_rows: 14364
- scored_rows: 2400
- candidate_rows: 12
- selected_images_candidates_v2.csv generated for manual review only.
- manual_review_template_v2.csv generated with pending review decisions.
- contact_sheet_v2.html generated.
- position_overlay_contact_sheet_v2.html generated.

### Guardrails
No selected_images.csv is generated by this v2 rescreen. Weak labels and
position overlays are review aids, not ground truth.


## Stage 1 v2 Candidate Re-Screen - 2026-06-05 14:23:06

### Reason
The first candidate set contained multiple images where atom columns were not
visually separable, lattice structure was unclear, or noise/blur dominated. Such
images are not suitable as first-round graph reproduction data.

### Command
```powershell
.\.venv\Scripts\python.exe scripts\stage1_rescreen_candidates.py --config configs\stage1_tem_imagenet_v2.yaml
```

### Parameters
- seed: 42
- candidate_count: 12
- min_position_points: 6
- max_quality_scored_images: 2400

### Results
- manifest_rows: 14364
- scored_rows: 2400
- candidate_rows: 12
- selected_images_candidates_v2.csv generated for manual review only.
- manual_review_template_v2.csv generated with pending review decisions.
- contact_sheet_v2.html generated.
- position_overlay_contact_sheet_v2.html generated.

### Guardrails
No selected_images.csv is generated by this v2 rescreen. Weak labels and
position overlays are review aids, not ground truth.


## Stage 1 Final Selection - 2026-06-05 14:47:29

### Human Review Result
The v2 12 candidate images were manually inspected and all accepted.

### Selected Images
- selected_count: 12
- image_ids: 14167, 13231, 14113, 08092, 13411, 13987, 04726, 00748, 00298, 08281, 13825, 06958
- selected_images_csv: outputs/stage1/selected_images.csv
- split: stage2_all

### Copied Data
- images: data/selected_raw/images
- position: data/selected_raw/position
- radius: data/selected_raw/radius
- positionRadius: data/selected_raw/positionRadius

### Interpretation
- selected_images.csv is the formal input for Stage 2.
- position files are atom-localization references/labels.
- graph classification labels do not yet have real manual labels.
- future graph classification must use weak labels first or require additional
  manual graph labels.

### Guardrails
No Stage 2 atom localization, model code, EGNN, ResNet baseline, or training was
performed in this closeout step.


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

## Stage 3 SciPy Backend Confirmation - 2026-06-05

### Context
The first Stage 3 test revealed that scipy was missing from the project .venv,
so the implementation included and exercised a pure Python Bowyer-Watson
fallback. To satisfy the requested scipy.spatial.Delaunay path, pip was enabled
with ensurepip, scipy was installed into .venv, and Stage 3 was rerun.

### Commands
```powershell
.\.venv\Scripts\python.exe -m ensurepip --upgrade
.\.venv\Scripts\python.exe -m pip install scipy
.\.venv\Scripts\python.exe -m unittest tests.test_stage3_delaunay_graphs -v
.\.venv\Scripts\python.exe scripts\stage3_build_delaunay_graphs.py --config configs\stage3_delaunay_graph.yaml
```

### Result
The final outputs in outputs/stage3 were regenerated after scipy installation.
graph_stats.csv no longer records the fallback backend in notes, so the final
Stage 3 artifacts should be treated as the scipy.spatial.Delaunay run.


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


## Stage 2b Final Diagnostic Note - 2026-06-05

### Supersession
Earlier Stage 2b diagnostic entries are retained as exploration history. The
current authoritative Stage 2b result is the final report at
outputs/stage2b/stage2b_alignment_report.md, generated after changing the score
definition to use both local max and local mean and a shared random background
sample per image.

### Final Interpretation
- Recommended transform counts: swapped_yx_minus1 for 10 images,
  raw_xy_minus1 for 2 images.
- raw_xy Stage 2 centers are not safe as the default input to Delaunay.
- Stage 2 centers should be regenerated only after human visual confirmation of
  the Stage 2b overlay comparison files.
- Until corrected centers are confirmed, Stage 3 and Stage 4 remain paused.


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

### Guardrails
This stage did not run ResNet and did not claim original-paper real MoS2
vacancy-line performance.


## Stage 8 Failure Interpretation and Stage 8b Preparation - 2026-06-06

### Observation
Stage 8 retrained EGNN on the Stage 7 geometry-sensitive synthetic dataset.
Both ablations were close to random performance:
- egnn_with_coords: test_accuracy=0.33333333, test_macro_f1=0.16922548.
- egnn_without_coords: test_accuracy=0.33333333, test_macro_f1=0.16666667.
- Training and validation losses stayed near loss ~= log(3), and accuracy
  stayed near 1/3.

### Interpretation
This is not a typical overfitting pattern. It is closer to underfitting or a
failure to learn the synthetic geometry labels. The result cannot be used to
claim that coordinates are useless. It only shows that the current EGNN-like
coordinate injection or the current geometry synthetic task design is
insufficient for a decisive coordinate-ablation result.

### Stage 8b Preparation
The next step should be Stage 8b diagnostics, without immediately training a
new model. Stage 8b should determine whether the geometry task is not separable
as designed, or whether the current EGNN-like coordinate pathway is too weak.

### Guardrails
No new model training, ResNet baseline, large module creation, full trace audit,
or FAILURE_REGISTRY.md was performed in this update.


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

### Goal
Assemble the Stage 1 through Stage 8b engineering reproduction into a
submission-ready interim report and ARA trace package.

### Outputs
- reports/stage9_reproduction_report.md
- reports/stage9_reproduction_report_short.md
- reports/REPORT_INDEX.md
- ara/FAILURE_REGISTRY.md
- ara/failure_registry.csv
- ara/REPRODUCTION_TRACE.md

### Results
- Registered 10 failure / negative-result entries.
- Marked the current valid pipeline from selected images through Stage 8b.
- Marked raw_xy Stage 2 centers and old Stage 3 graphs as superseded /
  invalidated.
- Preserved Stage 6 and Stage 8 metrics as synthetic-task failure evidence, not
  real defect-performance claims.

### Guardrails
No new model experiments, ResNet baseline, Stage 7 rebuild, or additional
training was performed in Stage 9. The report states that current labels are
synthetic and that the project cannot claim real TEM defect / vacancy
recognition performance.


## Stage 9b ARA Trace Visualization - 2026-06-07

### Goal
Convert the existing ARA trace into local visualization files and a
machine-readable DAG candidate for ARA / Orchestra-style import.

### Outputs
- ara_export/trace/graph.json
- ara_export/trace/graph.mmd
- ara_export/trace/trace_dashboard.html
- ara_export/trace/failure_timeline.html
- ara_export/trace/README.md

### Results
- stage_nodes: 13
- failure_nodes: 10
- graph.json includes node inputs, outputs, evidence files, claim status,
  failure ids, superseded_by, and invalidates fields.
- HTML dashboards expose valid pipeline, invalidated pipeline, failures,
  can/cannot claims, and evidence links.

### Guardrails
No model training, new experiment, or metric modification was performed. Missing
evidence must be marked explicitly rather than fabricated.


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
