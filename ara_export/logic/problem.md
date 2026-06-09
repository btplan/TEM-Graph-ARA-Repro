# Problem

## Original Paper Goal

The target paper, `Exploring Structure Diversity in Atomic Resolution Microscopy With Graph`, represents atomic-resolution microscopy images as graph data. The conceptual method chain is:

`atomic-resolution image -> atom localization -> planar graph -> graph sample -> node features + coordinates -> graph classifier`

## Why This Is An Engineering Reproduction

The original source code and original raw data links are unavailable. This export therefore documents an engineering-level reproduction rather than a numerical reproduction of the paper's reported metrics.

The project goal is to reproduce the operational chain and make all decisions auditable:

`TEM image -> atom centers -> Delaunay graph -> graph sample -> EGNN -> ARA trace`

## Substitute Data

TEM ImageNet v1.3 is used as substitute image data. The selected 12 images include image files and TEM ImageNet position / radius / positionRadius companion files. These position files are used as atom-center references after coordinate-order correction.

## Label Boundary

The current project does not have real defect ground truth. TEM ImageNet position files are atom-center references, not defect labels. The `defect_like` and `geometry_distortion_like` classes are synthetic labels created for engineering diagnostics only.

Current results cannot claim real TEM defect recognition, real vacancy recognition, or reproduction of the original paper's MoS2 vacancy / vacancy-line F1.
