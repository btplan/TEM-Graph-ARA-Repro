# tem-image-selection

## Purpose
Select diverse TEM ImageNet v1.3 image candidates for manual review before
atom localization and graph construction.

## Inputs
- configs/stage1_tem_imagenet.yaml
- data/external/TEM-ImageNet-v1.3/image
- optional companion folders such as position, params, radius, positionRadius

## Procedure
Run:

```powershell
.\.venv\Scripts\python.exe scripts\stage1_data_audit.py --config configs\stage1_tem_imagenet.yaml
```

The script scans the dataset root, creates an inventory, builds a per-image
manifest, proposes 12 diverse candidate images by file-size, image-area, and
image-index spread, and writes a manual review template.

## Outputs
- outputs/stage1/dataset_inventory.csv
- outputs/stage1/manifest.csv
- outputs/stage1/selected_images_candidates.csv
- outputs/stage1/manual_review_template.csv
- outputs/stage1/contact_sheet.html
- outputs/stage1/contact_sheet.png if Pillow is available

## Review Rules
- selected_images_candidates.csv is not selected_images.csv.
- is_final_selected must remain false until manual review is complete.
- Weak labels and rule labels are not ground truth.
- Record failures and fallback behavior in ara/EXPLORATION_LOG.md.

## Stage 1 Status
Script code and config are present. Python compile passed. Real dataset outputs
were not generated in the agent run because Python execution against the data
script was blocked by sandbox setup failure and approval timeouts.

## Post-Scaffold Check
- selected_images.csv has not been created.
- outputs/stage1 contains README.md only until the audit script is run.
- Human review remains required before any image becomes part of the final
  training set.

## Human-Run Output Check
- The user ran scripts/stage1_data_audit.py with configs/stage1_tem_imagenet.yaml.
- dataset_inventory.csv, manifest.csv, selected_images_candidates.csv,
  manual_review_template.csv, and contact_sheet.html were observed.
- manifest.csv contains 14364 image rows.
- selected_images_candidates.csv contains 12 candidate rows.
- All candidate rows keep is_final_selected=false.
- manual_review_template.csv keeps reviewer_decision=pending and
  include_in_stage2=pending.
- contact_sheet.png was not generated because Pillow is unavailable; use
  contact_sheet.html for manual review unless Pillow is installed and the script
  is rerun.

## Stage 1 v2 Re-Screen Final Procedure
- Reason: v1 candidates included multiple images with unclear atom columns,
  indistinct lattices, dominant noise texture, or blur, making them unsuitable
  as first-round graph reproduction inputs.
- Command:

```powershell
.\.venv\Scripts\python.exe scripts\stage1_rescreen_candidates.py --config configs\stage1_tem_imagenet_v2.yaml
```

- Outputs:
  - outputs/stage1/selected_images_candidates_v2.csv
  - outputs/stage1/manual_review_template_v2.csv
  - outputs/stage1/contact_sheet_v2.html
  - outputs/stage1/position_overlay_contact_sheet_v2.html
  - outputs/stage1/candidate_quality_scores_v2.csv
- Scoring: companion availability, minimum position point count, position-local
  atom contrast/SNR, global contrast, noise-to-contrast penalty, and
  perceptual-hash diversity filtering.
- Review rule: v2 candidates are not final selected images; selected_images.csv
  must not be created until manual review approves the set.
- Verification: py_compile passed, v2 unittest passed, and v2 script generated
  12 candidates from 2400 scored images.


## Stage 1 Update

### Procedure
Run scripts/stage1_data_audit.py with --config to generate inventory,
manifest, candidate list, manual review template, and contact sheet preview.

### Latest Outputs
- manifest_rows: 14364
- candidate_rows: 12
- contact_sheet_html: outputs\stage1\contact_sheet.html
- contact_sheet_png: 
- thumbnail_mode: html_fallback_no_pillow: ModuleNotFoundError

### Review Rule
selected_images_candidates.csv is not selected_images.csv. A human must inspect
manual_review_template.csv and the contact sheet before Stage 2.


## Stage 1 Update

### Procedure
Run scripts/stage1_data_audit.py with --config to generate inventory,
manifest, candidate list, manual review template, and contact sheet preview.

### Latest Outputs
- manifest_rows: 14364
- candidate_rows: 12
- contact_sheet_html: outputs\stage1\contact_sheet.html
- contact_sheet_png: 
- thumbnail_mode: html_fallback_no_pillow: ModuleNotFoundError

### Review Rule
selected_images_candidates.csv is not selected_images.csv. A human must inspect
manual_review_template.csv and the contact sheet before Stage 2.


## Stage 1 v2 Re-Screen
- Reason: v1 candidates included multiple images with unclear atom columns,
  indistinct lattices, dominant noise texture, or blur.
- Procedure: run scripts/stage1_rescreen_candidates.py with
  configs/stage1_tem_imagenet_v2.yaml.
- Scoring: require position/radius or positionRadius companions, enough
  position points, position-local atom contrast/SNR, global contrast, and a
  noise-to-contrast penalty.
- Outputs: selected_images_candidates_v2.csv, manual_review_template_v2.csv,
  contact_sheet_v2.html, and position_overlay_contact_sheet_v2.html.
- Status: 12 candidates generated for manual review only.


## Stage 1 v2 Re-Screen
- Reason: v1 candidates included multiple images with unclear atom columns,
  indistinct lattices, dominant noise texture, or blur.
- Procedure: run scripts/stage1_rescreen_candidates.py with
  configs/stage1_tem_imagenet_v2.yaml.
- Scoring: require position/radius or positionRadius companions, enough
  position points, position-local atom contrast/SNR, global contrast, and a
  noise-to-contrast penalty.
- Outputs: selected_images_candidates_v2.csv, manual_review_template_v2.csv,
  contact_sheet_v2.html, and position_overlay_contact_sheet_v2.html.
- Status: 12 candidates generated for manual review only.


## Stage 1 v2 Re-Screen
- Reason: v1 candidates included multiple images with unclear atom columns,
  indistinct lattices, dominant noise texture, or blur.
- Procedure: run scripts/stage1_rescreen_candidates.py with
  configs/stage1_tem_imagenet_v2.yaml.
- Scoring: require position/radius or positionRadius companions, enough
  position points, position-local atom contrast/SNR, global contrast, and a
  noise-to-contrast penalty.
- Outputs: selected_images_candidates_v2.csv, manual_review_template_v2.csv,
  contact_sheet_v2.html, and position_overlay_contact_sheet_v2.html.
- Status: 12 candidates generated for manual review only.


## Stage 1 Final Selection
- Human decision: all 12 v2 candidates accepted.
- selected_images.csv is the formal input to Stage 2 atom localization.
- Copied images and companion files into data/selected_raw.
- Position files are references/labels for atom localization, not proof of
  graph-class ground truth.
- Graph classification labels do not yet have real manual labels; later graph
  classification must use weak labels or additional manual graph labels.
- selected image ids: 14167, 13231, 14113, 08092, 13411, 13987, 04726, 00748, 00298, 08281, 13825, 06958


## Known Failure Modes and Fixes
- Failure mode: initial candidate selection can include blurry, noisy, or
  atom-column-unclear images.
- Fix: generate raw and position-overlay contact sheets, then perform manual
  review before creating selected_images.csv.
- Failure mode: companion files can make a low-quality image appear attractive.
- Fix: require visual atom-column clarity in addition to image/position/radius
  companion availability.
- Failure mode: command execution can fail under managed Windows sandboxing.
- Fix: rerun approved project commands and record the failure instead of
  pretending success.
