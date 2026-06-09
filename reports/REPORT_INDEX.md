# Stage 9 Report Index

## Reports

- `reports/stage9_reproduction_report.md`
- `reports/stage9_reproduction_report_short.md`
- `reports/REPORT_INDEX.md`
- `ara/REPRODUCTION_TRACE.md`
- `ara/FAILURE_REGISTRY.md`
- `ara/failure_registry.csv`

## Top 10 Result Files

1. `outputs/stage1/selected_images.csv`
2. `outputs/stage2c/corrected_centers_summary.csv`
3. `outputs/stage3_corrected/graph_stats.csv`
4. `outputs/stage3_corrected/manual_graph_qa.csv`
5. `outputs/stage4/graph_samples/graph_samples.pkl`
6. `outputs/stage4/graph_samples_summary.csv`
7. `outputs/stage5/synthetic_dataset_summary.csv`
8. `outputs/stage6/egnn_ablation_summary.csv`
9. `outputs/stage7_geometry/geometry_dataset_summary.csv`
10. `outputs/stage8b/enhanced_geometry_egnn_ablation_summary.csv`

## Top 10 Evidence Files

1. `outputs/stage1/final_selected_contact_sheet.html`
2. `outputs/stage2b/stage2b_alignment_report.md`
3. `outputs/stage2c/stage2c_summary.md`
4. `outputs/stage3_corrected/stage3_corrected_summary.md`
5. `outputs/stage4/stage4_summary.md`
6. `outputs/stage6b/stage6b_diagnostic_report.md`
7. `outputs/stage7_geometry/stage7_geometry_summary.md`
8. `outputs/stage8_geometry_egnn/stage8_geometry_egnn_summary.md`
9. `outputs/stage8b/stage8b_geometry_diagnostic_report.md`
10. `outputs/stage8b/stage8b_final_diagnostic_report.md`

## Current Valid Pipeline

`outputs/stage1/selected_images.csv`
-> `outputs/stage2c/corrected_centers`
-> `outputs/stage3_corrected/graphs`
-> `outputs/stage4/graph_samples`
-> `outputs/stage5/synthetic_graph_samples.pkl`
-> `outputs/stage6 / outputs/stage6b diagnostics`
-> `outputs/stage7_geometry/geometry_graph_samples.pkl`
-> `outputs/stage8b enhanced EGNN`

## Invalidated / Superseded Outputs

- `outputs/stage2/position_centers`: superseded because it used incorrect `raw_xy`.
- `outputs/stage3`: invalidated because it was built from raw_xy centers.
- `outputs/stage6` metrics: retained as synthetic intensity task failure evidence, not final performance.
- `outputs/stage8_geometry_egnn` random-level result: retained as coordinate-injection failure evidence, not proof that coordinates are useless.

## Claims Allowed In Advisor Report

- Engineering graph pipeline has been reproduced end to end.
- TEM ImageNet position parsing issue was found and corrected.
- Corrected Delaunay graph and graph samples were generated.
- Synthetic intensity labels exposed domain shift.
- Geometry synthetic task plus enhanced EGNN verified that coordinate information can be used by the model.
- ARA trace, evidence, claims, failure registry, and skills were produced.

## Claims That Must Be Avoided

- Real TEM defect recognition was achieved.
- `point_defect_like` is a real vacancy label.
- `line_distortion_like` or `line_defect_like` is a real vacancy line label.
- Original-paper MoS2 vacancy / vacancy-line F1 was reproduced.
- The 12 selected TEM ImageNet images contain confirmed real defects.
- Stage 8 random-level result proves coordinates are useless.

## Most Needed Future Data

- TEM images with confirmed real point defects.
- TEM images with confirmed line defects / vacancy lines.
- Expert normal / defect graph-level labels.
- Image-level material/domain metadata.
- A paper-like benchmark split that avoids image leakage while preserving enough labeled examples per class.
