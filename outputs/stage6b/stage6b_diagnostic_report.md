# Stage 6b EGNN Result Diagnostic Report

## Scope
This stage analyzes existing Stage 5 synthetic data and Stage 6 EGNN outputs.
It does not train new models, modify Stage 5 data, or run ResNet.

## Engineering Status
Stage 6 completed the engineering training loop: synthetic graph classification
models were trained, evaluated, and compared with/without coordinates.

## Why These Are Not Real Defect Metrics
Labels are synthetic. normal means synthetic_assumed_normal, and point/line
defect-like classes are produced by feature intensity depression. The metrics
cannot be interpreted as real TEM defect or vacancy recognition performance.

## normal_f1=0 Diagnosis
- with_coords test normal errors mostly predicted as: point_defect_like
- without_coords test normal errors mostly predicted as: point_defect_like
- with_coords error counts: {'point_defect_like': 241}
- without_coords error counts: {'point_defect_like': 241}
- normal_f1=0 is most consistent with test normal samples being mapped into the
  point_defect_like decision region, not with successful normal recognition.

## Split and Image Distribution
- train image_ids: 08281, 13231, 13411
- val image_ids: 13987
- test image_ids: 14113, 14167
- worst test image_ids by normal_f1 / macro_f1: 14113, 14167, 14113, 14167

## Feature Distribution Shift
- normal train mean feature: 0.88409221
- normal test mean feature: 0.64623121
- normal test minus train: -0.2378610000000001
- A large train/test shift means the current image-level split is exposing
  image-domain variation that the simple synthetic labels do not control.

## Coordinate Ablation Interpretation
- with-minus-without test macro F1 gap: 0.02715646
- The small gap is expected because current synthetic labels are generated
  mainly by 9D intensity feature depression. Geometry is not the dominant label
  mechanism, so this task is not geometry-sensitive enough to validate the
  original paper's coordinate conclusions.

## Synthetic Dataset Defects
- The synthetic normal class is assumed normal, not expert normal.
- The point/line labels are created by feature scaling, not physical defects.
- The image-level split creates domain shift across image_id.
- The test split can have normal feature distributions that are closer to
  point_defect_like than train normal samples.

## Recommendations
- Do not interpret Stage 6 as reliable normal / defect recognition.
- ResNet baseline is useful, but the first priority should be a
  geometry-sensitive synthetic task if the next question is coordinate ablation.
- If the next question is model comparison on the same flawed synthetic labels,
  run ResNet patch baseline with the same split and document the same caveats.
- For paper-like claims, collect real defect images and expert/manual labels.

## Outputs
- with_coords predictions: outputs/stage6b/egnn_with_coords_predictions.csv
- without_coords predictions: outputs/stage6b/egnn_without_coords_predictions.csv
- per_image_metrics: outputs/stage6b/per_image_metrics.csv
- feature_by_label: outputs/stage6b/feature_distribution_by_label.csv
- normal_failure_cases_html: outputs/stage6b/normal_failure_cases.html
- normal_failure_cases_png_status: written
