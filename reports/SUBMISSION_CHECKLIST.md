# Stage 9 v1 Submission Checklist

## Self-Check Status

Status: pass for v1 advisor submission.

Scope checked:

- No new experiments were added.
- No model was trained.
- No metrics were changed.
- Failure records were preserved.
- Prohibited performance claims appear only in "cannot claim" / limitation sections.

## Current Submit-Ready Files

Recommended advisor-facing files:

- `reports/stage9_reproduction_report.md`
- `reports/stage9_reproduction_report_short.md`
- `reports/REPORT_INDEX.md`

Supporting ARA trace files:

- `ara/REPRODUCTION_TRACE.md`
- `ara/FAILURE_REGISTRY.md`
- `ara/failure_registry.csv`
- `ara/CLAIMS.md`
- `ara/EVIDENCE.md`
- `ara/TASK_GRAPH.yaml`
- `ara/SKILLS/`

## Required File Existence Check

- `reports/stage9_reproduction_report.md`: exists.
- `reports/stage9_reproduction_report_short.md`: exists.
- `reports/REPORT_INDEX.md`: exists.
- `ara/REPRODUCTION_TRACE.md`: exists.
- `ara/FAILURE_REGISTRY.md`: exists.
- `ara/failure_registry.csv`: exists.
- `ara/EVIDENCE.md`: exists.
- `ara/CLAIMS.md`: exists.
- `ara/TASK_GRAPH.yaml`: exists.
- `ara/SKILLS/`: exists.

## Current Valid Pipeline

`outputs/stage1/selected_images.csv`
-> `outputs/stage2c/corrected_centers`
-> `outputs/stage3_corrected/graphs`
-> `outputs/stage4/graph_samples`
-> `outputs/stage5/synthetic labels`
-> `outputs/stage6 / outputs/stage6b diagnostics`
-> `outputs/stage7_geometry/geometry labels`
-> `outputs/stage8b enhanced EGNN`

## Invalidated / Superseded Outputs

- `outputs/stage2/position_centers`: superseded because it used raw_xy coordinate parsing.
- `outputs/stage3`: invalidated because it was built from wrong raw_xy centers.
- `outputs/stage6` metrics: retained only as intensity synthetic task failure evidence.
- `outputs/stage8_geometry_egnn` random-level metrics: retained only as original coordinate-injection failure evidence, not proof that coordinates are useless.

## Key Result Summary

- Stage 4 extracted 958 graph samples.
- Stage 4 main_train_candidate=true samples: 834.
- Stage 5 intensity synthetic dataset: 2502 samples, balanced across three classes.
- Stage 6 showed cross-image generalization failure: test normal_f1=0.
- Stage 6b diagnosed intensity/domain shift: test normal mean feature was lower than train normal.
- Stage 7 geometry synthetic dataset: 2502 samples, features and edge_index unchanged, coords/rel_coords changed.
- Stage 8 original EGNN-like model was near random on geometry labels.
- Stage 8b geometry statistics baseline best test macro F1: 0.8986.
- Stage 8b enhanced EGNN with_coords test macro F1: 1.0.
- Stage 8b enhanced EGNN without_coords test macro F1: 0.1667.

## Key Failure Records

Registered failure / negative result entries: 10.

- F001: Stage 1 sandbox command execution instability.
- F002: Stage 1 v1 candidate images were blurry/noisy.
- F003: Stage 2 raw_xy position overlays did not align atom columns.
- F004: Stage 2b found swapped_yx to be the correct coordinate interpretation.
- F005: Old Stage 3 graph invalidated because it used raw_xy centers.
- F006: 13825 graph was chain-like / row-only.
- F007: 08092 graph was pairwise / sparse.
- F008: Stage 6 intensity/domain shift caused test normal_f1=0.
- F009: Stage 8 original geometry EGNN did not learn.
- F010: Stage 8b showed coordinate input needed stronger injection.

## Claims Allowed For Advisor Report

- This is an engineering-level reproduction, not a numerical reproduction.
- The original source code and original data were unavailable.
- TEM ImageNet v1.3 was used as substitute image data.
- The TEM image -> atom centers -> corrected Delaunay graph -> graph sample -> EGNN diagnostic chain has been run end to end.
- TEM ImageNet position coordinate interpretation was diagnosed and corrected from raw_xy to swapped_yx.
- Synthetic intensity labels exposed image/domain shift.
- Geometry synthetic labels plus enhanced EGNN show that the engineered model can use coordinate information in a synthetic geometry task.
- ARA-style trace, evidence, claims, skills, and failure registry were produced.
- The ARA artifacts are a small-scale practice of reproducible STEM+ML infrastructure.

## Claims That Must Be Avoided

- Do not claim real TEM defect recognition.
- Do not claim point_defect_like is a real vacancy label.
- Do not claim line_defect_like or line_distortion_like is a real vacancy-line label.
- Do not claim original-paper real MoS2 vacancy / vacancy-line F1 was reproduced.
- Do not claim the current model has real material-defect recognition capability.
- Do not claim the 12 TEM ImageNet images contain confirmed real defects.
- Do not claim Stage 8 random-level performance proves coordinates are useless.
- Do not claim an automated experiment system has been completed.

## Boundary Statements Present In Report

- Engineering-level reproduction, not numerical reproduction: present.
- Original source code and original data unavailable: present.
- TEM ImageNet v1.3 is substitute data: present.
- The 12 selected images do not guarantee real defects: present.
- Synthetic labels are not ground truth: present.
- Stage 8b only validates coordinate use in a synthetic geometry task: present.
- No real vacancy / defect recognition performance claim: present.

## Recommended Submission Package

Minimal package for advisor:

- `reports/stage9_reproduction_report_short.md`
- `reports/stage9_reproduction_report.md`
- `reports/REPORT_INDEX.md`

Add if advisor wants audit trail:

- `ara/REPRODUCTION_TRACE.md`
- `ara/FAILURE_REGISTRY.md`
- `ara/CLAIMS.md`

Internal ARA package:

- `ara/failure_registry.csv`
- `ara/EVIDENCE.md`
- `ara/EXPLORATION_LOG.md`
- `ara/TASK_GRAPH.yaml`
- `ara/SKILLS/`

Trace visualization package:

- `ara_export/trace/graph.json`
- `ara_export/trace/graph.mmd`
- `ara_export/trace/trace_dashboard.html`
- `ara_export/trace/trace_dashboard_zh.html`
- `ara_export/trace/failure_timeline.html`
- `ara_export/trace/README.md`

Best local HTML for advisor review:

- `ara_export/trace/trace_dashboard.html`
- Chinese version: `ara_export/trace/trace_dashboard_zh.html`

## Next Work

- Acquire TEM images with confirmed real point defects and line defects.
- Add expert/manual graph-level labels for normal / vacancy / line defect.
- Train models on true labels, not synthetic labels.
- Add ResNet patch baseline with the same split and label boundary.
- Compare enhanced EGNN against a closer original-paper EGNN implementation.
- Keep ARA trace and failure registry updated as the project moves from engineering reproduction to scientific validation.
