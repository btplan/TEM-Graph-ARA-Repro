"""Stage 1 data audit and candidate image selection.

This module is intentionally standard-library first. Pillow is used only when
available to render PNG thumbnails/contact sheets; HTML previews are always
generated as the dependency-free fallback.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import struct
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


IMAGE_COLUMNS = [
    "image_id",
    "image_path",
    "image_ext",
    "image_size_bytes",
    "width",
    "height",
    "has_position",
    "position_path",
    "has_params",
    "params_path",
    "has_radius",
    "radius_path",
    "has_positionRadius",
    "positionRadius_path",
    "weak_label_status",
]

CANDIDATE_COLUMNS = [
    "candidate_rank",
    "image_id",
    "image_path",
    "image_ext",
    "image_size_bytes",
    "width",
    "height",
    "diversity_size_bin",
    "diversity_area_bin",
    "selection_reason",
    "is_final_selected",
    "manual_review_required",
]

REVIEW_COLUMNS = [
    "candidate_rank",
    "image_id",
    "image_path",
    "width",
    "height",
    "diversity_size_bin",
    "diversity_area_bin",
    "reviewer_decision",
    "include_in_stage2",
    "reviewer_notes",
    "manual_label_policy",
]


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{"):
        return json.loads(text)
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        if not isinstance(loaded, dict):
            raise ValueError(f"Config root must be a mapping: {config_path}")
        return loaded
    except ModuleNotFoundError:
        return _parse_simple_yaml(text)


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, raw.strip()))

    def parse_scalar(value: str) -> Any:
        value = value.strip()
        if value in {"true", "True"}:
            return True
        if value in {"false", "False"}:
            return False
        if value in {"null", "None", "~"}:
            return None
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            return value[1:-1]
        try:
            return int(value)
        except ValueError:
            pass
        try:
            return float(value)
        except ValueError:
            return value

    def parse_list(start: int, indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        index = start
        while index < len(lines):
            line_indent, content = lines[index]
            if line_indent < indent:
                break
            if line_indent != indent or not content.startswith("- "):
                break
            value = content[2:].strip()
            if value:
                items.append(parse_scalar(value))
                index += 1
            else:
                item, index = parse_block(index + 1, indent + 2)
                items.append(item)
        return items, index

    def parse_block(start: int, indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        index = start
        while index < len(lines):
            line_indent, content = lines[index]
            if line_indent < indent:
                break
            if line_indent > indent:
                raise ValueError(f"Invalid indentation near: {content}")
            key, sep, value = content.partition(":")
            if not sep:
                raise ValueError(f"Invalid mapping line: {content}")
            key = key.strip()
            value = value.strip()
            if value:
                mapping[key] = parse_scalar(value)
                index += 1
                continue
            if index + 1 >= len(lines) or lines[index + 1][0] <= indent:
                mapping[key] = {}
                index += 1
                continue
            next_indent, next_content = lines[index + 1]
            if next_content.startswith("- "):
                mapping[key], index = parse_list(index + 1, next_indent)
            else:
                mapping[key], index = parse_block(index + 1, next_indent)
        return mapping, index

    parsed, end = parse_block(0, 0)
    if end != len(lines):
        raise ValueError("Could not parse full YAML config")
    return parsed


def run_stage1(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    random.seed(seed)

    dataset_root = Path(config["dataset"]["root"])
    image_dir = dataset_root / config["dataset"].get("image_dir", "image")
    companion_dirs = dict(config["dataset"].get("companion_dirs", {}))
    outputs = config["outputs"]
    ara = config["ara"]

    accepted_exts = {
        ext.lower()
        for ext in config.get("selection", {}).get(
            "accepted_extensions", [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]
        )
    }
    candidate_count = int(config.get("selection", {}).get("candidate_count", 12))

    _ensure_output_dirs(outputs, ara)
    inventory_rows = build_dataset_inventory(dataset_root)
    _write_csv(Path(outputs["dataset_inventory_csv"]), inventory_rows)

    companion_maps = build_companion_maps(dataset_root, companion_dirs)
    manifest_rows = build_manifest(image_dir, accepted_exts, companion_maps)
    _write_csv(Path(outputs["manifest_csv"]), manifest_rows, IMAGE_COLUMNS)

    enriched_rows = assign_diversity_bins(manifest_rows)
    candidate_rows = select_candidate_images(enriched_rows, candidate_count)
    _write_csv(Path(outputs["selected_images_candidates_csv"]), candidate_rows, CANDIDATE_COLUMNS)

    review_rows = build_manual_review_rows(candidate_rows)
    _write_csv(Path(outputs["manual_review_template_csv"]), review_rows, REVIEW_COLUMNS)

    preview_info = write_contact_sheet_and_thumbnails(candidate_rows, outputs)
    ensure_ara_scaffold(config, len(manifest_rows), len(candidate_rows), preview_info)

    return {
        "dataset_inventory_csv": str(Path(outputs["dataset_inventory_csv"])),
        "manifest_csv": str(Path(outputs["manifest_csv"])),
        "selected_images_candidates_csv": str(Path(outputs["selected_images_candidates_csv"])),
        "manual_review_template_csv": str(Path(outputs["manual_review_template_csv"])),
        "contact_sheet_html": str(Path(outputs["contact_sheet_html"])),
        "contact_sheet_png": str(Path(outputs["contact_sheet_png"])),
        "tem_image_selection_skill": str(Path(ara["skills"]["tem_image_selection"])),
        "manifest_rows": len(manifest_rows),
        "candidate_rows": len(candidate_rows),
        "preview": preview_info,
    }


def _ensure_output_dirs(outputs: dict[str, Any], ara: dict[str, Any]) -> None:
    for key in (
        "stage1_dir",
        "thumbnails_dir",
    ):
        Path(outputs[key]).mkdir(parents=True, exist_ok=True)
    for path_key in (
        "spec_path",
        "task_graph_path",
        "exploration_log_path",
    ):
        Path(ara[path_key]).parent.mkdir(parents=True, exist_ok=True)
    Path(ara["evidence_dir"]).mkdir(parents=True, exist_ok=True)
    Path(ara["claims_dir"]).mkdir(parents=True, exist_ok=True)
    for skill_path in ara["skills"].values():
        Path(skill_path).parent.mkdir(parents=True, exist_ok=True)


def build_dataset_inventory(dataset_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not dataset_root.exists():
        return [
            {
                "entry_name": dataset_root.name,
                "entry_path": str(dataset_root),
                "entry_type": "missing",
                "file_count": "0",
                "extension_counts": "",
                "sample_files": "",
                "status": "missing_dataset_root",
            }
        ]

    for entry in sorted(dataset_root.iterdir(), key=lambda item: item.name.lower()):
        if entry.is_dir():
            file_count, ext_counts, samples = _scan_directory_files(entry)
            rows.append(
                {
                    "entry_name": entry.name,
                    "entry_path": str(entry),
                    "entry_type": "directory",
                    "file_count": str(file_count),
                    "extension_counts": _format_counter(ext_counts),
                    "sample_files": "|".join(samples),
                    "status": "ok",
                }
            )
        else:
            rows.append(
                {
                    "entry_name": entry.name,
                    "entry_path": str(entry),
                    "entry_type": "file",
                    "file_count": "1",
                    "extension_counts": entry.suffix.lower(),
                    "sample_files": entry.name,
                    "status": "ok",
                }
            )
    return rows


def _scan_directory_files(directory: Path) -> tuple[int, Counter[str], list[str]]:
    count = 0
    ext_counts: Counter[str] = Counter()
    samples: list[str] = []
    with os.scandir(directory) as iterator:
        for entry in iterator:
            if entry.is_file():
                count += 1
                ext_counts[Path(entry.name).suffix.lower() or "<no_ext>"] += 1
                if len(samples) < 8:
                    samples.append(entry.name)
    return count, ext_counts, samples


def _format_counter(counter: Counter[str]) -> str:
    return "|".join(f"{key}:{counter[key]}" for key in sorted(counter))


def build_companion_maps(
    dataset_root: Path, companion_dirs: dict[str, str]
) -> dict[str, dict[str, Path]]:
    maps: dict[str, dict[str, Path]] = {}
    for name, relative_dir in companion_dirs.items():
        directory = dataset_root / relative_dir
        paths: dict[str, Path] = {}
        if directory.exists():
            with os.scandir(directory) as iterator:
                for entry in iterator:
                    if entry.is_file():
                        paths[Path(entry.name).stem] = Path(entry.path)
        maps[name] = paths
    return maps


def build_manifest(
    image_dir: Path,
    accepted_exts: set[str],
    companion_maps: dict[str, dict[str, Path]],
) -> list[dict[str, str]]:
    if not image_dir.exists():
        return []

    image_paths: list[Path] = []
    with os.scandir(image_dir) as iterator:
        for entry in iterator:
            if entry.is_file() and Path(entry.name).suffix.lower() in accepted_exts:
                image_paths.append(Path(entry.path))

    rows: list[dict[str, str]] = []
    for image_path in sorted(image_paths, key=lambda path: path.name.lower()):
        width, height = read_image_size(image_path)
        stat = image_path.stat()
        row = {
            "image_id": image_path.stem,
            "image_path": str(image_path),
            "image_ext": image_path.suffix.lower(),
            "image_size_bytes": str(stat.st_size),
            "width": str(width or ""),
            "height": str(height or ""),
            "weak_label_status": "unreviewed_candidate_pool",
        }
        for companion in ("position", "params", "radius", "positionRadius"):
            path = companion_maps.get(companion, {}).get(image_path.stem)
            row[f"has_{companion}"] = "true" if path else "false"
            row[f"{companion}_path"] = str(path) if path else ""
        rows.append(row)
    return rows


def read_image_size(path: Path) -> tuple[int | None, int | None]:
    suffix = path.suffix.lower()
    if suffix == ".png":
        try:
            with path.open("rb") as handle:
                header = handle.read(24)
            if header.startswith(b"\x89PNG\r\n\x1a\n") and header[12:16] == b"IHDR":
                width, height = struct.unpack(">II", header[16:24])
                return int(width), int(height)
        except OSError:
            return None, None
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except Exception:
        return None, None


def assign_diversity_bins(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    if not rows:
        return []
    size_values = [int(row["image_size_bytes"]) for row in rows]
    area_values = [_safe_int(row.get("width")) * _safe_int(row.get("height")) for row in rows]
    size_thresholds = _quartile_thresholds(size_values)
    area_thresholds = _quartile_thresholds(area_values)
    enriched: list[dict[str, str]] = []
    for row, area in zip(rows, area_values):
        next_row = dict(row)
        next_row["diversity_size_bin"] = _bin_label(int(row["image_size_bytes"]), size_thresholds)
        next_row["diversity_area_bin"] = _bin_label(area, area_thresholds)
        enriched.append(next_row)
    return enriched


def _safe_int(value: str | None) -> int:
    try:
        return int(value or 0)
    except ValueError:
        return 0


def _quartile_thresholds(values: list[int]) -> tuple[int, int, int]:
    ordered = sorted(values)
    if not ordered:
        return (0, 0, 0)
    return (
        ordered[int((len(ordered) - 1) * 0.25)],
        ordered[int((len(ordered) - 1) * 0.50)],
        ordered[int((len(ordered) - 1) * 0.75)],
    )


def _bin_label(value: int, thresholds: tuple[int, int, int]) -> str:
    if value <= thresholds[0]:
        return "q1_low"
    if value <= thresholds[1]:
        return "q2_mid_low"
    if value <= thresholds[2]:
        return "q3_mid_high"
    return "q4_high"


def select_candidate_images(rows: list[dict[str, str]], candidate_count: int) -> list[dict[str, str]]:
    if candidate_count <= 0:
        return []
    if len(rows) <= candidate_count:
        selected = list(rows)
    else:
        selected = []
        seen: set[str] = set()
        sorted_views = [
            sorted(rows, key=lambda row: int(row["image_size_bytes"])),
            sorted(rows, key=lambda row: (_safe_int(row["width"]) * _safe_int(row["height"]), row["image_id"])),
            sorted(rows, key=lambda row: row["image_id"]),
        ]
        for view_name, ordered in zip(("file size", "image area", "image index"), sorted_views):
            for index in _spread_indices(len(ordered), candidate_count):
                row = ordered[index]
                if row["image_id"] in seen:
                    continue
                selected.append(row)
                seen.add(row["image_id"])
                if len(selected) >= candidate_count:
                    break
            if len(selected) >= candidate_count:
                break
        if len(selected) < candidate_count:
            for row in sorted(rows, key=lambda item: item["image_id"]):
                if row["image_id"] not in seen:
                    selected.append(row)
                    seen.add(row["image_id"])
                if len(selected) >= candidate_count:
                    break

    candidates: list[dict[str, str]] = []
    for rank, row in enumerate(selected[:candidate_count], start=1):
        candidates.append(
            {
                "candidate_rank": str(rank),
                "image_id": row["image_id"],
                "image_path": row["image_path"],
                "image_ext": row["image_ext"],
                "image_size_bytes": row["image_size_bytes"],
                "width": row["width"],
                "height": row["height"],
                "diversity_size_bin": row.get("diversity_size_bin", ""),
                "diversity_area_bin": row.get("diversity_area_bin", ""),
                "selection_reason": (
                    "diversity proxy candidate based on file-size, image-area, "
                    "and image-index spread; requires manual review"
                ),
                "is_final_selected": "false",
                "manual_review_required": "true",
            }
        )
    return candidates


def _spread_indices(length: int, count: int) -> list[int]:
    if length <= 0:
        return []
    if count <= 1:
        return [0]
    return sorted({round(i * (length - 1) / (count - 1)) for i in range(count)})


def build_manual_review_rows(candidate_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row in candidate_rows:
        rows.append(
            {
                "candidate_rank": row["candidate_rank"],
                "image_id": row["image_id"],
                "image_path": row["image_path"],
                "width": row["width"],
                "height": row["height"],
                "diversity_size_bin": row["diversity_size_bin"],
                "diversity_area_bin": row["diversity_area_bin"],
                "reviewer_decision": "pending",
                "include_in_stage2": "pending",
                "reviewer_notes": "",
                "manual_label_policy": "weak labels are not ground truth",
            }
        )
    return rows


def write_contact_sheet_and_thumbnails(
    candidate_rows: list[dict[str, str]], outputs: dict[str, Any]
) -> dict[str, str]:
    html_path = Path(outputs["contact_sheet_html"])
    png_path = Path(outputs["contact_sheet_png"])
    thumbnails_dir = Path(outputs["thumbnails_dir"])
    thumbnails_dir.mkdir(parents=True, exist_ok=True)

    html_path.write_text(_build_contact_sheet_html(candidate_rows), encoding="utf-8")
    info = {"html": str(html_path), "png": "", "thumbnail_mode": "html_only"}

    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception as exc:
        info["thumbnail_mode"] = f"html_fallback_no_pillow: {exc.__class__.__name__}"
        return info

    thumb_size = 160
    label_height = 34
    cols = 4
    rows = max(1, (len(candidate_rows) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * thumb_size, rows * (thumb_size + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for idx, row in enumerate(candidate_rows):
        image_path = Path(row["image_path"])
        col = idx % cols
        row_idx = idx // cols
        x0 = col * thumb_size
        y0 = row_idx * (thumb_size + label_height)
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image.thumbnail((thumb_size, thumb_size))
                thumb_path = thumbnails_dir / f"{row['candidate_rank']}_{row['image_id']}.png"
                image.save(thumb_path)
                paste_x = x0 + (thumb_size - image.width) // 2
                paste_y = y0 + (thumb_size - image.height) // 2
                sheet.paste(image, (paste_x, paste_y))
        except Exception:
            draw.rectangle([x0 + 8, y0 + 8, x0 + thumb_size - 8, y0 + thumb_size - 8], outline="red")
        label = f"{row['candidate_rank']}. {row['image_id']} {row['diversity_size_bin']}"
        draw.text((x0 + 4, y0 + thumb_size + 4), label[:28], fill="black", font=font)

    sheet.save(png_path)
    info["png"] = str(png_path)
    info["thumbnail_mode"] = "pillow_png"
    return info


def _build_contact_sheet_html(candidate_rows: list[dict[str, str]]) -> str:
    cards = []
    for row in candidate_rows:
        image_uri = Path(row["image_path"]).resolve().as_uri()
        label = html.escape(
            f"{row['candidate_rank']}. {row['image_id']} "
            f"{row['width']}x{row['height']} {row['diversity_size_bin']}"
        )
        reason = html.escape(row["selection_reason"])
        cards.append(
            f"<figure><img src=\"{image_uri}\" alt=\"{label}\">"
            f"<figcaption>{label}<br>{reason}</figcaption></figure>"
        )
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TEM Image Candidates Contact Sheet</title>
<style>
body { font-family: Georgia, serif; margin: 24px; background: #f7f2ea; color: #1d1b16; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 18px; }
figure { margin: 0; padding: 12px; background: #fffaf0; border: 1px solid #d9c7aa; }
img { width: 100%; max-height: 220px; object-fit: contain; background: #111; }
figcaption { margin-top: 8px; font-size: 13px; line-height: 1.35; }
</style>
</head>
<body>
<h1>TEM Image Candidates Contact Sheet</h1>
<p>These are review candidates only. They are not the final training set.</p>
<div class="grid">
""" + "\n".join(cards) + """
</div>
</body>
</html>
"""


def ensure_ara_scaffold(
    config: dict[str, Any],
    manifest_count: int,
    candidate_count: int,
    preview_info: dict[str, str],
) -> None:
    ara = config["ara"]
    _write_if_missing(
        Path(ara["spec_path"]),
        """# ARA Engineering Reproduction Spec

## Objective
Reproduce the TEM graph workflow from "Exploring Structure Diversity in Atomic
Resolution Microscopy With Graph" at engineering level, because original source
code and original data links are unavailable.

## Scope
Stage 1 covers project scaffolding, configuration, TEM ImageNet v1.3 inventory,
manifest creation, candidate image preview, and manual review templates.

## Non-Goals
Stage 1 does not train models, implement EGNN, implement ResNet, or treat weak
labels as ground truth.

## Reproducibility Rules
- All random seeds default to 42.
- Scripts must accept --config.
- Runtime paths must come from configs/*.yaml.
- Weak labels and rule labels are evidence proxies, not ground truth.
""",
    )
    _write_if_missing(
        Path(ara["task_graph_path"]),
        """version: 1
project: TEM-Graph-ARA-Repro
nodes:
  - id: stage1_tem_image_selection
    status: in_progress
    outputs:
      - outputs/stage1/dataset_inventory.csv
      - outputs/stage1/manifest.csv
      - outputs/stage1/selected_images_candidates.csv
      - outputs/stage1/manual_review_template.csv
  - id: stage2_atom_localization
    status: pending
  - id: stage3_delaunay_graph_construction
    status: pending
  - id: stage4_feature_and_weak_label_generation
    status: pending
  - id: stage5_egnn_defect_classification
    status: pending
  - id: stage6_ara_reproduction_report
    status: pending
edges:
  - from: stage1_tem_image_selection
    to: stage2_atom_localization
  - from: stage2_atom_localization
    to: stage3_delaunay_graph_construction
  - from: stage3_delaunay_graph_construction
    to: stage4_feature_and_weak_label_generation
  - from: stage4_feature_and_weak_label_generation
    to: stage5_egnn_defect_classification
  - from: stage5_egnn_defect_classification
    to: stage6_ara_reproduction_report
""",
    )
    _write_if_missing(
        Path(ara["evidence_dir"]) / "README.md",
        """# Evidence

Store verifiable run outputs, command logs, metrics, overlays, and reports here.
Each claim in ara/CLAIMS should point to concrete evidence.
""",
    )
    _write_if_missing(
        Path(ara["claims_dir"]) / "README.md",
        """# Claims

Store claims that are supported by evidence. Do not claim numerical reproduction
when only engineering reproduction evidence exists.
""",
    )
    for key, path_text in ara["skills"].items():
        path = Path(path_text)
        _write_if_missing(path, _skill_template(key))

    _append_exploration_log(
        Path(ara["exploration_log_path"]),
        manifest_count,
        candidate_count,
        preview_info,
        config,
    )
    _append_tem_selection_skill(
        Path(ara["skills"]["tem_image_selection"]),
        manifest_count,
        candidate_count,
        preview_info,
    )


def _skill_template(skill_key: str) -> str:
    title = skill_key.replace("_", "-")
    return f"""# {title}

## Purpose
Document the reproducible procedure, parameters, outputs, failures, and review
criteria for this ARA stage.

## Inputs
- configs/*.yaml
- Stage-specific upstream outputs

## Outputs
- Stage-specific CSV, image preview, metrics, report, or log files

## Rules
- Use seed 42 unless config explicitly records a different seed.
- Read paths from configs/*.yaml.
- Do not treat weak labels as ground truth.
- Record failures and fallback behavior in ara/EXPLORATION_LOG.md.
"""


def _append_exploration_log(
    path: Path,
    manifest_count: int,
    candidate_count: int,
    preview_info: dict[str, str],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = f"""

## Stage 1 Run - {timestamp}

### Goal
Create project scaffold, scan TEM ImageNet v1.3, generate dataset inventory,
manifest, candidate image list, preview contact sheet, and manual review
template.

### Parameters
- seed: {config.get("seed", 42)}
- dataset_root: {config["dataset"]["root"]}
- candidate_count_requested: {config.get("selection", {}).get("candidate_count", 12)}

### Results
- manifest_rows: {manifest_count}
- candidate_rows: {candidate_count}
- contact_sheet_html: {preview_info.get("html", "")}
- contact_sheet_png: {preview_info.get("png", "")}
- thumbnail_mode: {preview_info.get("thumbnail_mode", "")}

### Interpretation
Candidates are proposed for manual review only. They are not final selected
training images.

### Next Step
Human reviewer should inspect manual_review_template.csv and contact sheet,
then approve or edit the final selected image list before Stage 2.
"""
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _append_tem_selection_skill(
    path: Path,
    manifest_count: int,
    candidate_count: int,
    preview_info: dict[str, str],
) -> None:
    text = f"""

## Stage 1 Update

### Procedure
Run scripts/stage1_data_audit.py with --config to generate inventory,
manifest, candidate list, manual review template, and contact sheet preview.

### Latest Outputs
- manifest_rows: {manifest_count}
- candidate_rows: {candidate_count}
- contact_sheet_html: {preview_info.get("html", "")}
- contact_sheet_png: {preview_info.get("png", "")}
- thumbnail_mode: {preview_info.get("thumbnail_mode", "")}

### Review Rule
selected_images_candidates.csv is not selected_images.csv. A human must inspect
manual_review_template.csv and the contact sheet before Stage 2.
"""
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _write_if_missing(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="\n")


def _write_csv(
    path: Path, rows: list[dict[str, str]], fieldnames: list[str] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 TEM ImageNet audit")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    summary = run_stage1(args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
