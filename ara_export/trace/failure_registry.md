# Failure Registry

This registry records negative results, invalidated outputs, and corrective
decisions observed during the engineering reproduction. These entries are part
of the ARA trace and should be cited before making performance claims.

| failure_id | stage | symptom | root cause | fix_or_decision | status |
| --- | --- | --- | --- | --- | --- |
| F001 | Stage 1 | Sandbox / command execution instability during project runs | Managed Windows sandbox occasionally failed to spawn commands | Rerun approved project commands; record command status honestly | mitigated |
| F002 | Stage 1 | v1 candidate images included blurry/noisy images | Image selection heuristic overemphasized diversity and companion files | Re-screened v2 and manually accepted 12 clearer candidates | fixed |
| F003 | Stage 2 | Position overlays did not align atom columns | Position file interpreted as raw x,y | Ran Stage 2b alignment diagnostic | fixed |
| F004 | Stage 2b | Best overlay was second transform | TEM ImageNet position file behaves like row,column / y,x | Adopted `swapped_yx` uniformly in Stage 2c | fixed |
| F005 | Stage 3 | Old Delaunay graph invalid | Built from raw_xy centers | Invalidated `outputs/stage3`; rebuilt corrected Stage 3 | fixed |
| F006 | Stage 3c | 13825 graph chain-like / row-only | Graph topology not suitable for main training despite valid positions | Set `train_candidate=false`; keep as QA-only | mitigated |
| F007 | Stage 3c | 08092 graph pairwise / sparse | Delaunay pruning produced no clear 2D neighbor graph | Set `train_candidate=false`; keep as QA-only | mitigated |
| F008 | Stage 6 | test normal_f1=0 on intensity synthetic task | Cross-image intensity/domain shift; labels dominated by intensity | Stage 6b diagnostic; do not claim real defect performance | diagnosed |
| F009 | Stage 8 | original geometry EGNN did not learn | Original coordinate injection too weak or insufficient for task | Stage 8b diagnostic and enhanced coordinate injection | fixed_for_synthetic_task |
| F010 | Stage 8b | Need stronger coordinate input | Stage 8 used only squared distance in edge message | Enhanced EGNN with explicit dx/dy/distance/rel_coords | fixed_for_synthetic_task |

See machine-readable registry: `ara/failure_registry.csv`.
