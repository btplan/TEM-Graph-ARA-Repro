# Claims

## Can Claim
- Built a synthetic graph classification dataset that can be used for EGNN
  engineering training.
- Preserved label_source to distinguish synthetic labels from real labels.
- Prepared inputs for later with-coordinate / without-coordinate ablation.
- Completed synthetic graph classification EGNN engineering training.
- Implemented with-coordinate / without-coordinate EGNN ablation.
- Produced auditable train/val/test metrics, confusion matrices, and training
  curves.
- EGNN training, evaluation, and ablation code chain has run end to end.
- Found cross-image generalization issues in the current synthetic dataset.
- Recorded normal_f1=0 failure cases.
- Built a geometry-sensitive synthetic dataset.
- Avoided intensity depression as the main label signal in the geometry dataset.
- Prepared a more appropriate dataset for coordinate ablation.

## Cannot Claim
- Cannot claim these synthetic labels are real vacancy / defect ground truth.
- Cannot claim reproduction of the original paper's real defect-recognition
  performance.
- Cannot claim line_defect_like is equivalent to a real S vacancy line.
- Cannot claim synthetic label is a real TEM defect label.
- Cannot claim coordinate ablation results are equivalent to the original paper
  unless a later task is geometry-sensitive enough.
- Cannot claim the current model reliably recognizes normal / defect.
- Cannot claim current test metrics represent real TEM defect recognition
  performance.
- Cannot claim geometry_distortion_like is equivalent to a real vacancy line.
- Cannot claim this is expert-labeled defect data.
- Cannot claim results on this dataset represent real TEM defect-recognition
  performance.


## Stage 8 Geometry EGNN Claims

### Can Claim
- Completed EGNN with/without coordinate ablation on a geometry-sensitive synthetic task.
- Produced auditable training curves, confusion matrices, and test metrics.
- Verified whether the current engineering implementation can use coordinate
  information.
- Recorded that Stage 8 with_coords and without_coords both performed near
  random level on the current geometry-sensitive synthetic task.
- Identified Stage 8b as the next diagnostic step to separate task-design
  failure from weak EGNN-like coordinate injection.

### Cannot Claim
- Cannot claim geometry synthetic labels are real vacancy / defect labels.
- Cannot claim these results are equivalent to the original paper's real MoS2
  vacancy-line experiment.
- Cannot claim the model has real material-defect recognition capability.
- Cannot claim coordinates are useless based on Stage 8.
- Cannot claim Stage 8 successfully validated coordinate sensitivity, because
  loss stayed near log(3) and accuracy stayed near 1/3 for both ablations.


## Stage 8b Diagnostic Claims

### Can Claim
- Found that Stage 8 original geometry EGNN did not learn.
- Systematically diagnosed geometry-task separability and coordinate-injection
  issues.
- Verified whether enhanced coordinate inputs or reconstructed synthetic
  geometry tasks are needed.

### Cannot Claim
- Cannot claim Stage 8 random-level results prove coordinates are useless.
- Cannot claim the model reproduces the original paper's EGNN performance.
- Cannot claim geometry synthetic labels are real defect labels.


## Stage 9 Advisor Report Claims

### Can Claim
- Completed an engineering-level reproduction chain from TEM ImageNet images to
  atom centers, corrected Delaunay graphs, graph samples, synthetic labels, and
  EGNN diagnostics.
- Found and corrected the TEM ImageNet position coordinate interpretation issue.
- Built ARA trace artifacts including evidence, claims, skills, reproduction
  trace, and failure registry.
- Demonstrated that the synthetic geometry task is separable and that enhanced
  coordinate injection can use spatial coordinates.
- Positioned the project methodologically as a small-scale practice of
  reproducible STEM+ML infrastructure: structural quantification, traceable
  metadata/evidence, and auditable failure records.

### Cannot Claim
- Cannot claim real TEM defect recognition.
- Cannot claim point_defect_like is a real vacancy label.
- Cannot claim line_defect_like or line_distortion_like is a real vacancy-line
  label.
- Cannot claim reproduction of original-paper real MoS2 vacancy /
  vacancy-line F1.
- Cannot claim the 12 TEM ImageNet images contain confirmed real defects
  without expert confirmation.
- Cannot claim automated experimentation has been completed.
- Cannot claim the STEM+ML Primer background itself validates the synthetic
  labels or the model as real defect recognition.
