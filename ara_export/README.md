# ARA Export Package

## What This Package Is

This is an ARA-compatible export package for the TEM Graph EGNN engineering reproduction project. It packages reports, claims, trace files, failure records, configs, scripts, source code, selected metrics, and representative figures.

It is intended for upload to an ARA / Orchestra-style platform or to GitHub as an agent-native research artifact.

## What This Package Is Not

- It is not a full TEM ImageNet v1.3 data release.
- It is not a real defect-recognition benchmark.
- It is not evidence that real vacancy / vacancy-line labels were identified.
- It is not a claim that original-paper real MoS2 vacancy F1 was reproduced.

## How To Read

Recommended reading order:

1. `PAPER.md`
2. `logic/problem.md`
3. `logic/experiments.md`
4. `logic/claims.md`
5. `logic/limitations.md`
6. `trace/reproduction_trace.md`
7. `trace/failure_registry.md`
8. `evidence/reports/SUBMISSION_CHECKLIST.md`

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

- `outputs/stage2/position_centers`: superseded because raw_xy coordinate parsing was incorrect.
- `outputs/stage3`: invalidated because it was built from raw_xy centers.
- Stage 6 metrics: retained as intensity synthetic task failure evidence only.
- Stage 8 original EGNN-like metrics: retained as coordinate-injection failure evidence only, not proof that coordinates are useless.

## How To Rerun Locally

1. Create or reuse a Python 3.11 virtual environment.
2. Install dependencies including PyTorch, SciPy, scikit-learn, and NumPy.
3. Download TEM ImageNet v1.3 separately.
4. Update `src/configs/*.yaml` paths if needed.
5. Run scripts from `src/execution/scripts/` with `--config`.

Example:

```powershell
.\.venv\Scripts\python.exe scripts\stage8b_geometry_diagnostics.py --config configs\stage8b_geometry_diagnostics.yaml
```

## Data Packaging Boundary

The full TEM ImageNet v1.3 dataset is not included. This package only includes selected metadata, key metrics, representative figures, reports, source/config/scripts, trace files, and skills.

## Priority Files For ARA / Orchestra Upload

- `PAPER.md`
- `MANIFEST.yaml`
- `logic/claims.md`
- `logic/limitations.md`
- `trace/exploration_tree.yaml`
- `trace/reproduction_trace.md`
- `trace/failure_registry.csv`
- `evidence/reports/SUBMISSION_CHECKLIST.md`
- `skills/`
