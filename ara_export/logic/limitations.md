# Limitations

## Scientific Claim Boundary

- The current project cannot claim real TEM defect recognition.
- The current project cannot claim real vacancy recognition.
- The current project cannot claim real vacancy-line recognition.
- Synthetic labels are not real defect ground truth.
- `point_defect_like` is not a real vacancy label.
- `line_defect_like` and `line_distortion_like` are not real vacancy-line labels.
- Current metrics do not reproduce original-paper real MoS2 vacancy / vacancy-line F1.
- The 12 selected TEM ImageNet images are not guaranteed to contain real defects.

## Data Boundary

TEM ImageNet v1.3 is used as substitute data. Only selected-image metadata and representative evidence are included in this export. The full TEM ImageNet v1.3 dataset is not packaged. Users must download the dataset separately if they want to rerun from raw image data.

## Engineering Boundary

The export demonstrates an engineering chain and an ARA-style trace. It is not an automated experiment platform. It does not include a real expert-labeling workflow. It does not include a ResNet baseline.

## Next Required Work

- Add true defect-containing TEM images.
- Add expert/manual labels for normal, vacancy, and line defect classes.
- Re-train and evaluate on real labels.
- Add ResNet patch baseline.
- Compare enhanced EGNN with a closer original-paper EGNN implementation.
