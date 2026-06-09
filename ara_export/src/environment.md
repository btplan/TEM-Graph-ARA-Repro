# Environment

## Runtime

- Operating environment: Windows / PowerShell project environment.
- Intended user environment: Windows 11 + VS Code.
- Python executable used: `.venv\Scripts\python.exe`.
- Python version observed: `3.11.9`.
- Random seed: `42`.

## Key Dependencies

- PyTorch: `2.12.0+cpu`.
- SciPy: `1.17.1`.
- scikit-learn: `1.9.0`.
- NumPy: installed as dependency in `.venv`.
- Pure PyTorch EGNN implementation; no torch-geometric dependency is required.

## Important Commands

Representative commands used in the reproduction chain:

```powershell
.\.venv\Scripts\python.exe scripts\stage1_data_audit.py --config configs\stage1_tem_imagenet.yaml
.\.venv\Scripts\python.exe scripts\stage2b_position_alignment_diagnostic.py --config configs\stage2b_position_alignment.yaml
.\.venv\Scripts\python.exe scripts\stage2c_prepare_corrected_centers.py --config configs\stage2c_corrected_centers.yaml
.\.venv\Scripts\python.exe scripts\stage3_corrected_build_delaunay_graphs.py --config configs\stage3_corrected_delaunay_graph.yaml
.\.venv\Scripts\python.exe scripts\stage4_extract_graph_samples.py --config configs\stage4_graph_samples.yaml
.\.venv\Scripts\python.exe scripts\stage5_build_synthetic_labels.py --config configs\stage5_synthetic_labels.yaml
.\.venv\Scripts\python.exe scripts\stage6_train_egnn.py --config configs\stage6_egnn_train.yaml --use_coords true
.\.venv\Scripts\python.exe scripts\stage6_train_egnn.py --config configs\stage6_egnn_train.yaml --use_coords false
.\.venv\Scripts\python.exe scripts\stage6b_diagnose_egnn_results.py --config configs\stage6b_egnn_diagnostics.yaml
.\.venv\Scripts\python.exe scripts\stage7_build_geometry_sensitive_labels.py --config configs\stage7_geometry_sensitive_labels.yaml
.\.venv\Scripts\python.exe scripts\stage8_train_geometry_egnn.py --config configs\stage8_geometry_egnn_train.yaml --use_coords true
.\.venv\Scripts\python.exe scripts\stage8_train_geometry_egnn.py --config configs\stage8_geometry_egnn_train.yaml --use_coords false
.\.venv\Scripts\python.exe scripts\stage8b_geometry_diagnostics.py --config configs\stage8b_geometry_diagnostics.yaml
.\.venv\Scripts\python.exe scripts\stage8b_train_enhanced_geometry_egnn.py --config configs\stage8b_geometry_diagnostics.yaml --use_coords true
.\.venv\Scripts\python.exe scripts\stage8b_train_enhanced_geometry_egnn.py --config configs\stage8b_geometry_diagnostics.yaml --use_coords false
```

## Data Requirement

This export does not include the full TEM ImageNet v1.3 dataset. To rerun from raw data, download TEM ImageNet v1.3 separately and update the relevant config paths.
