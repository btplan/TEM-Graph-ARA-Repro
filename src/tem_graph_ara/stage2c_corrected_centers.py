"""Generate corrected Stage 2c atom centers using a uniform swapped_yx transform."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage1_rescreen_candidates import read_png_grayscale
from tem_graph_ara.stage2_position_centers import (
    draw_circle_outline,
    draw_filled_circle,
    draw_title_band,
    write_rgb_png,
)


SOURCE_NAME = "tem_imagenet_position_corrected"
TRANSFORM_NAME = "swapped_yx"

CENTER_COLUMNS = [
    "image_id",
    "atom_id",
    "x",
    "y",
    "radius",
    "source",
    "transform_name",
]

SUMMARY_COLUMNS = [
    "image_id",
    "n_centers",
    "width",
    "height",
    "n_in_bounds",
    "n_out_of_bounds",
    "has_radius",
    "has_position_radius",
    "mean_radius",
    "min_x",
    "max_x",
    "min_y",
    "max_y",
    "qa_status",
    "notes",
]


def prepare_corrected_centers(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    transform_name = str(config.get("transform", {}).get("name", TRANSFORM_NAME))
    if transform_name != TRANSFORM_NAME:
        raise ValueError(f"Stage 2c requires transform.name={TRANSFORM_NAME}")

    selected_rows = _read_csv(Path(config["inputs"]["selected_images_csv"]))
    centers_dir = Path(config["outputs"]["corrected_centers_dir"])
    overlays_dir = Path(config["outputs"]["corrected_overlays_dir"])
    summary_csv = Path(config["outputs"]["corrected_summary_csv"])
    summary_md = Path(config["outputs"]["summary_md"])
    centers_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, str]] = []
    centers_files: list[str] = []
    overlay_files: list[str] = []

    for selected in selected_rows:
        result = process_selected_image(selected, config, centers_dir, overlays_dir)
        summary_rows.append(result["summary_row"])
        centers_files.append(result["centers_csv"])
        if result["overlay_png"]:
            overlay_files.append(result["overlay_png"])

    _write_csv(summary_csv, summary_rows, SUMMARY_COLUMNS)
    _write_summary_markdown(summary_md, summary_rows, centers_files, overlay_files, config)
    _append_ara_documents(config, summary_rows)

    return {
        "processed_images": len(selected_rows),
        "centers_files": centers_files,
        "overlay_files": overlay_files,
        "summary_csv": str(summary_csv),
        "summary_md": str(summary_md),
        "warnings": [row["qa_status"] for row in summary_rows if row["qa_status"] != "pass"],
    }


def process_selected_image(
    selected: dict[str, str],
    config: dict[str, Any],
    centers_dir: Path,
    overlays_dir: Path,
) -> dict[str, str | dict[str, str]]:
    image_id = selected["image_id"]
    image_path = _resolve_existing_path(
        selected.get("image_path", ""), Path(config["inputs"]["images_dir"]) / f"{image_id}.png"
    )
    position_path = _resolve_existing_path(
        selected.get("position_path", ""),
        Path(config["inputs"]["position_dir"]) / f"{image_id}.txt",
    )
    radius_path = _resolve_existing_path(
        selected.get("radius_path", ""), Path(config["inputs"]["radius_dir"]) / f"{image_id}.txt"
    )
    position_radius_path = _resolve_existing_path(
        selected.get("position_radius_path", "") or selected.get("positionRadius_path", ""),
        Path(config["inputs"]["positionRadius_dir"]) / f"{image_id}.txt",
    )

    width, height = selected_dimensions(selected)
    image = None
    image_error = ""
    try:
        image = read_png_grayscale(image_path)
        width = int(image["width"])
        height = int(image["height"])
    except Exception as exc:
        image_error = f"image_parse_failed:{exc.__class__.__name__}"

    position_records, position_error = parse_xy_like_file(position_path)
    position_radius_records, position_radius_error = parse_position_radius_file(position_radius_path)
    scalar_radius, radius_error = parse_radius_file(radius_path)
    centers = corrected_centers(position_records, position_radius_records, scalar_radius)

    centers_csv = centers_dir / f"{image_id}_centers.csv"
    _write_csv(centers_csv, center_rows(image_id, centers), CENTER_COLUMNS)

    overlay_png = overlays_dir / f"{image_id}_corrected_overlay.png"
    if image is not None:
        write_corrected_overlay_png(overlay_png, image, image_id, centers)

    summary_row = summary_row_from_centers(
        image_id=image_id,
        centers=centers,
        width=width,
        height=height,
        has_radius=scalar_radius is not None,
        has_position_radius=bool(position_radius_records),
        notes=build_notes(
            image_error=image_error,
            position_error=position_error,
            radius_error=radius_error,
            position_radius_error=position_radius_error,
            position_records=position_records,
            position_radius_records=position_radius_records,
        ),
    )
    return {
        "summary_row": summary_row,
        "centers_csv": str(centers_csv),
        "overlay_png": str(overlay_png) if image is not None else "",
    }


def parse_xy_like_file(path: Path) -> tuple[list[dict[str, float]], str]:
    if not path.exists():
        return [], "missing"
    records: list[dict[str, float]] = []
    bad_lines = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 2:
            if line.strip():
                bad_lines += 1
            continue
        try:
            records.append({"col1": float(parts[0]), "col2": float(parts[1])})
        except ValueError:
            bad_lines += 1
    if not records:
        return [], "empty_or_unparseable"
    if bad_lines:
        return records, f"bad_lines:{bad_lines}"
    return records, ""


def parse_position_radius_file(path: Path) -> tuple[list[dict[str, float]], str]:
    if not path.exists():
        return [], "missing"
    records: list[dict[str, float]] = []
    bad_lines = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) < 3:
            if line.strip():
                bad_lines += 1
            continue
        try:
            records.append(
                {"col1": float(parts[0]), "col2": float(parts[1]), "radius": float(parts[2])}
            )
        except ValueError:
            bad_lines += 1
    if not records:
        return [], "empty_or_unparseable"
    if bad_lines:
        return records, f"bad_lines:{bad_lines}"
    return records, ""


def parse_radius_file(path: Path) -> tuple[float | None, str]:
    if not path.exists():
        return None, "missing"
    try:
        values = [float(part) for part in path.read_text(encoding="utf-8", errors="ignore").split()]
    except ValueError:
        return None, "parse_failed"
    if not values:
        return None, "empty"
    return values[0], ""


def corrected_centers(
    position_records: list[dict[str, float]],
    position_radius_records: list[dict[str, float]],
    scalar_radius: float | None,
) -> list[dict[str, float]]:
    centers: list[dict[str, float]] = []
    use_position_radius = len(position_radius_records) == len(position_records)
    for index, record in enumerate(position_records):
        radius = math.nan
        if use_position_radius:
            radius = position_radius_records[index].get("radius", math.nan)
        elif scalar_radius is not None:
            radius = scalar_radius
        centers.append(
            {
                "x": record["col2"],
                "y": record["col1"],
                "radius": radius,
            }
        )
    return centers


def center_rows(image_id: str, centers: list[dict[str, float]]) -> list[dict[str, str]]:
    rows = []
    for atom_id, center in enumerate(centers, start=1):
        radius = center.get("radius", math.nan)
        rows.append(
            {
                "image_id": image_id,
                "atom_id": str(atom_id),
                "x": f"{center['x']:.6f}",
                "y": f"{center['y']:.6f}",
                "radius": "" if math.isnan(radius) else f"{radius:.6f}",
                "source": SOURCE_NAME,
                "transform_name": TRANSFORM_NAME,
            }
        )
    return rows


def summary_row_from_centers(
    *,
    image_id: str,
    centers: list[dict[str, float]],
    width: int,
    height: int,
    has_radius: bool,
    has_position_radius: bool,
    notes: list[str],
) -> dict[str, str]:
    xs = [center["x"] for center in centers]
    ys = [center["y"] for center in centers]
    radii = [center["radius"] for center in centers if not math.isnan(center.get("radius", math.nan))]
    out_count = out_of_bounds_count(centers, width, height)
    qa_status = "pass" if centers and out_count == 0 and not failure_notes(notes) else "warning"
    if not centers or any(note.startswith("position_") for note in notes):
        qa_status = "fail" if not centers else qa_status
    return {
        "image_id": image_id,
        "n_centers": str(len(centers)),
        "width": str(width),
        "height": str(height),
        "n_in_bounds": str(len(centers) - out_count),
        "n_out_of_bounds": str(out_count),
        "has_radius": bool_text(has_radius),
        "has_position_radius": bool_text(has_position_radius),
        "mean_radius": "" if not radii else f"{sum(radii) / len(radii):.6f}",
        "min_x": "" if not xs else f"{min(xs):.6f}",
        "max_x": "" if not xs else f"{max(xs):.6f}",
        "min_y": "" if not ys else f"{min(ys):.6f}",
        "max_y": "" if not ys else f"{max(ys):.6f}",
        "qa_status": qa_status,
        "notes": ";".join(notes),
    }


def build_notes(
    *,
    image_error: str,
    position_error: str,
    radius_error: str,
    position_radius_error: str,
    position_records: list[dict[str, float]],
    position_radius_records: list[dict[str, float]],
) -> list[str]:
    notes = ["manual_stage2b_review_selected_overlay_2_swapped_yx", "no_minus1_applied"]
    if image_error:
        notes.append(image_error)
    if position_error:
        notes.append(f"position_{position_error}")
    if radius_error:
        notes.append(f"radius_{radius_error}")
    if position_radius_error and position_radius_error != "missing":
        notes.append(f"positionRadius_{position_radius_error}")
    if position_radius_records and len(position_radius_records) != len(position_records):
        notes.append(f"positionRadius_count_mismatch:{len(position_radius_records)}:{len(position_records)}")
    return notes


def out_of_bounds_count(centers: list[dict[str, float]], width: int, height: int) -> int:
    return sum(
        1
        for center in centers
        if center["x"] < 0 or center["x"] >= width or center["y"] < 0 or center["y"] >= height
    )


def failure_notes(notes: list[str]) -> bool:
    return any("parse_failed" in note or "empty_or_unparseable" in note for note in notes)


def write_corrected_overlay_png(
    path: Path,
    image: dict[str, Any],
    image_id: str,
    centers: list[dict[str, float]],
) -> None:
    width = int(image["width"])
    height = int(image["height"])
    pixels = [[[value, value, value] for value in row] for row in image["pixels"]]
    draw_title_band(pixels, f"ID {image_id} N {len(centers)} {TRANSFORM_NAME}")
    for center in centers:
        if center["x"] < 0 or center["x"] >= width or center["y"] < 0 or center["y"] >= height:
            continue
        radius = center.get("radius", math.nan)
        if math.isnan(radius):
            draw_filled_circle(pixels, center["x"], center["y"], 2.0, [255, 0, 0])
        else:
            draw_circle_outline(pixels, center["x"], center["y"], max(1.5, radius), [255, 0, 0])
            draw_filled_circle(pixels, center["x"], center["y"], 1.4, [255, 0, 0])
    write_rgb_png(path, pixels, width, height)


def _write_summary_markdown(
    path: Path,
    summary_rows: list[dict[str, str]],
    centers_files: list[str],
    overlay_files: list[str],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    warning_count = sum(row["qa_status"] != "pass" for row in summary_rows)
    text = f"""# Stage 2c Corrected Centers Summary

## Scope
Stage 2c regenerates atom center CSV files with a single manually selected
coordinate interpretation for all selected images.

## Decision
- Stage 2 original raw_xy parsing is incorrect.
- Stage 2b manual review found the second overlay interpretation to be most
  accurate.
- The selected interpretation is swapped_yx: x = second column, y = first
  column.
- No minus1 offset is applied.

## Downstream Boundary
- Later Delaunay graph construction must use
  {config["outputs"]["corrected_centers_dir"]}.
- Previous Stage 3 graph results based on raw_xy Stage 2 centers are invalid
  and must be rerun.
- This stage does not run Delaunay, extract graph samples, create weak labels,
  or train models.

## Results
- processed_images: {len(summary_rows)}
- warning_or_fail_count: {warning_count}
- corrected_centers_dir: {config["outputs"]["corrected_centers_dir"]}
- corrected_overlays_dir: {config["outputs"]["corrected_overlays_dir"]}
- corrected_summary_csv: {config["outputs"]["corrected_summary_csv"]}

## Per-Image Summary
| image_id | n_centers | n_in_bounds | n_out_of_bounds | qa_status | notes |
| --- | ---: | ---: | ---: | --- | --- |
"""
    for row in summary_rows:
        text += (
            f"| {row['image_id']} | {row['n_centers']} | {row['n_in_bounds']} | "
            f"{row['n_out_of_bounds']} | {row['qa_status']} | {row['notes']} |\n"
        )
    text += "\n## Generated Files\n"
    for item in centers_files:
        text += f"- corrected_centers: {item}\n"
    for item in overlay_files:
        text += f"- corrected_overlay: {item}\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _append_ara_documents(config: dict[str, Any], summary_rows: list[dict[str, str]]) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    point_summary = ", ".join(f"{row['image_id']}:{row['n_centers']}" for row in summary_rows)
    oob_summary = ", ".join(
        f"{row['image_id']}:{row['n_out_of_bounds']}oob"
        for row in summary_rows
        if row["n_out_of_bounds"] != "0"
    )
    section = f"""

## Stage 2c Corrected Centers - {timestamp}

### Decision
Stage 2 original raw_xy parsing is incorrect. Stage 2b manual review found the
second overlay interpretation to be most accurate, so all selected images now
use swapped_yx: x = second column, y = first column. No minus1 offset is used.

### Command
```powershell
.\\.venv\\Scripts\\python.exe scripts\\stage2c_prepare_corrected_centers.py --config configs\\stage2c_corrected_centers.yaml
```

### Results
- processed_images: {len(summary_rows)}
- transform_name: {TRANSFORM_NAME}
- source: {SOURCE_NAME}
- corrected_centers_dir: {config["outputs"]["corrected_centers_dir"]}
- corrected_overlays_dir: {config["outputs"]["corrected_overlays_dir"]}
- corrected_summary_csv: {config["outputs"]["corrected_summary_csv"]}
- summary_md: {config["outputs"]["summary_md"]}
- point_counts: {point_summary}
- out_of_bounds_after_correction: {oob_summary or "none"}

### Guardrails
Later Delaunay must use outputs/stage2c/corrected_centers. Previous Stage 3
graph outputs based on raw_xy Stage 2 centers are invalid and must be rerun.
No graph sample extraction, weak labeling, EGNN, ResNet, or model training was
performed in Stage 2c.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["atom_localization"]),
        "# atom-localization\n",
        f"""

## Stage 2c Corrected Centers
- Stage 2 raw_xy position parsing is incorrect for the selected data.
- Stage 2b manual review chose overlay 2, corresponding to swapped_yx.
- Uniform transform: x = second column, y = first column.
- No minus1 offset is applied.
- Corrected centers live in {config["outputs"]["corrected_centers_dir"]}.
- Corrected overlays live in {config["outputs"]["corrected_overlays_dir"]}.
- Downstream Delaunay must use Stage 2c outputs; previous raw_xy Stage 3 graphs
  are invalid and need rerun.
""",
    )
    _update_task_graph(Path(ara["task_graph_path"]))


def _update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            """version: 1
project: TEM-Graph-ARA-Repro
status: stage2c_corrected_centers_complete
nodes:
  - id: stage2c_corrected_centers
    title: Corrected swapped_yx position centers
    status: completed
edges: []
""",
            encoding="utf-8",
            newline="\n",
        )
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("status: "):
            lines[index] = "status: stage2c_corrected_centers_complete"
            break
    text = "\n".join(lines) + "\n"
    if "id: stage2c_corrected_centers" not in text:
        marker = "  - id: stage3_delaunay_graph_construction"
        node = """  - id: stage2c_corrected_centers
    title: Corrected swapped_yx position centers
    status: completed
    outputs:
      - outputs/stage2c/corrected_centers
      - outputs/stage2c/corrected_overlays
      - outputs/stage2c/corrected_centers_summary.csv
      - outputs/stage2c/stage2c_summary.md
"""
        text = text.replace(marker, node + marker, 1)
    text = text.replace(
        "  - id: stage3_delaunay_graph_construction\n    title: Delaunay graph construction\n    status: paused_pending_position_alignment_confirmation",
        "  - id: stage3_delaunay_graph_construction\n    title: Delaunay graph construction\n    status: invalidated_needs_rerun_with_stage2c",
        1,
    )
    text = text.replace(
        "  - id: stage3_delaunay_graph_construction\n    title: Delaunay graph construction\n    status: completed",
        "  - id: stage3_delaunay_graph_construction\n    title: Delaunay graph construction\n    status: invalidated_needs_rerun_with_stage2c",
        1,
    )
    text = text.replace(
        "  - from: stage2b_position_alignment_diagnostic\n    to: stage3_delaunay_graph_construction\n",
        "",
        1,
    )
    if "  - from: stage2b_position_alignment_diagnostic\n    to: stage2c_corrected_centers" not in text:
        text += "  - from: stage2b_position_alignment_diagnostic\n    to: stage2c_corrected_centers\n"
    if "  - from: stage2c_corrected_centers\n    to: stage3_delaunay_graph_construction" not in text:
        text += "  - from: stage2c_corrected_centers\n    to: stage3_delaunay_graph_construction\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _resolve_existing_path(csv_path: str, fallback: Path) -> Path:
    if csv_path and Path(csv_path).exists():
        return Path(csv_path)
    return fallback


def selected_dimensions(selected: dict[str, str]) -> tuple[int, int]:
    try:
        return int(selected.get("width", 0) or 0), int(selected.get("height", 0) or 0)
    except ValueError:
        return 0, 0


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _append_text(path: Path, default_header: str, section: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else default_header
    path.write_text(existing + section, encoding="utf-8", newline="\n")


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Stage 2c corrected swapped_yx centers")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    summary = prepare_corrected_centers(args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
