# Stage 8b Final Diagnostic Report

## Stage 8 Failure
Stage 8 failure is not evidence that coordinates are useless. Stage 8 showed
loss near log(3) and accuracy near 1/3 for both ablations, which is closer to
underfitting / non-learning.

## Geometry Statistics Baseline
- best_test_macro_f1: 0.89858714
- interpretation: geometry statistics baseline is strong; Stage 7 contains separable geometry signal.

## Enhanced EGNN
- enhanced_with_coords_test_macro_f1: 1.00000000
- enhanced_without_coords_test_macro_f1: 0.16666667
- with_minus_without_macro_f1: 0.83333333
- interpretation: enhanced with_coords is meaningfully better, supporting a coordinate-injection explanation.
- caveat: enhanced with_coords may solve this engineered synthetic task too easily; this validates coordinate access but not real-defect difficulty.

## Most Likely Cause
Most likely cause: original Stage 8 coordinate injection was too weak.

## Stage 8 Reference Metrics
- egnn_with_coords: test_macro_f1=0.16922548, test_accuracy=0.33333333
- egnn_without_coords: test_macro_f1=0.16666667, test_accuracy=0.33333333

## Required Answers
1. Stage 8 failure is most consistent with underfitting / non-learning; the
   final cause depends on whether statistics baselines and enhanced EGNN are
   above random.
2. geometry statistics baseline can diagnose whether the synthetic geometry
   task is separable without graph neural networks.
3. enhanced EGNN with_coords must be compared to enhanced without_coords before
   claiming coordinate pathway improvement.
4. If enhanced with_coords still cannot learn while statistics baseline is also
   random, Stage 7 should be rebuilt with stronger or cleaner geometry
   perturbations.
5. If enhanced with_coords learns and without_coords does not, the original
   Stage 8 failure likely came from weak coordinate injection.
6. These results still cannot claim real TEM defect / vacancy recognition
   performance.
