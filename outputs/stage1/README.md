# Stage 1 Outputs

This directory is reserved for generated Stage 1 audit outputs.

Expected generated files after running:

```powershell
.\.venv\Scripts\python.exe scripts\stage1_data_audit.py --config configs\stage1_tem_imagenet.yaml
```

- dataset_inventory.csv
- manifest.csv
- selected_images_candidates.csv
- manual_review_template.csv
- contact_sheet.html
- contact_sheet.png when Pillow is available
- thumbnails/*

These files are not committed as placeholders. They must be generated from the
local TEM ImageNet v1.3 dataset.
