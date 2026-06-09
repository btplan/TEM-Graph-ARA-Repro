# ARA Engineering Reproduction Spec

## Objective
Reproduce the TEM graph workflow from "Exploring Structure Diversity in Atomic
Resolution Microscopy With Graph" at engineering level. The original source
code and original data links are unavailable, so this project targets a
transparent, auditable engineering reproduction rather than exact numerical
reproduction.

## Stage 1 Scope
Stage 1 creates the project scaffold, configuration, TEM ImageNet v1.3 data
inventory, manifest, candidate image preview, and manual review template.

## Required Stage 1 Outputs
- outputs/stage1/dataset_inventory.csv
- outputs/stage1/manifest.csv
- outputs/stage1/selected_images_candidates.csv
- outputs/stage1/manual_review_template.csv
- outputs/stage1/contact_sheet.html
- outputs/stage1/contact_sheet.png when Pillow is available
- ara/EXPLORATION_LOG.md
- ara/TASK_GRAPH.yaml
- ara/SKILLS/*/SKILL.md

## Reproducibility Rules
- All seeds default to 42.
- Every script must accept --config.
- All paths must be read from configs/*.yaml.
- Candidate images are not the final training set.
- Weak labels and rule labels are not ground truth.

## Stage 1 Non-Goals
- Do not implement EGNN.
- Do not implement ResNet.
- Do not train models.
- Do not create selected_images.csv before human review.
