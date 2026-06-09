"""Prepare Stage 2 atom center CSVs from TEM ImageNet position files."""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage1_rescreen_candidates import read_png_grayscale


CENTER_COLUMNS = ["image_id", "atom_id", "x", "y", "radius", "source"]
SUMMARY_COLUMNS = [
    "image_id",
    "n_centers",
    "width",
    "height",
    "has_radius",
    "has_position_radius",
    "mean_radius",
    "min_x",
    "max_x",
    "min_y",
    "max_y",
    "qa_status",
]

SOURCE_NAME = "tem_imagenet_position"


def prepare_position_centers(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    selected_rows = _read_csv(Path(config["inputs"]["selected_images_csv"]))
    centers_dir = Path(config["outputs"]["centers_dir"])
    overlays_dir = Path(config["outputs"]["overlays_dir"])
    summary_csv = Path(config["outputs"]["summary_csv"])
    qa_md = Path(config["outputs"]["qa_md"])
    centers_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, str]] = []
    centers_files: list[str] = []
    overlay_files: list[str] = []

    for selected in selected_rows:
        result = process_selected_image(selected, config, centers_dir, overlays_dir)
        summary_rows.append(result["summary_row"])
        centers_files.append(result["centers_csv"])
        if result.get("overlay_png"):
            overlay_files.append(result["overlay_png"])

    _write_csv(summary_csv, summary_rows, SUMMARY_COLUMNS)
    _write_qa_markdown(qa_md, summary_rows, centers_files, overlay_files, config)
    _append_ara_documents(config, summary_rows)

    return {
        "processed_images": len(selected_rows),
        "centers_files": centers_files,
        "overlay_files": overlay_files,
        "summary_csv": str(summary_csv),
        "qa_md": str(qa_md),
        "warnings": [
            row["qa_status"] for row in summary_rows if row["qa_status"] != "pass"
        ],
    }


def process_selected_image(
    selected: dict[str, str],
    config: dict[str, Any],
    centers_dir: Path,
    overlays_dir: Path,
) -> dict[str, Any]:
    image_id = selected["image_id"]
    image_path = _resolve_existing_path(
        selected.get("image_path", ""), Path(config["inputs"]["images_dir"]) / f"{image_id}.png"
    )
    position_path = _resolve_existing_path(
        selected.get("position_path", ""),
        Path(config["inputs"]["position_dir"]) / f"{image_id}.txt",
    )
    radius_path = _resolve_existing_path(
        selected.get("radius_path", ""),
        Path(config["inputs"]["radius_dir"]) / f"{image_id}.txt",
    )
    position_radius_path = _resolve_existing_path(
        selected.get("position_radius_path", "") or selected.get("positionRadius_path", ""),
        Path(config["inputs"]["positionRadius_dir"]) / f"{image_id}.txt",
    )

    width, height = _selected_dimensions(selected)
    try:
        image = read_png_grayscale(image_path)
        width = int(image["width"])
        height = int(image["height"])
        image_error = ""
    except Exception as exc:
        image = None
        image_error = f"image_parse_failed:{exc.__class__.__name__}"

    position_points, position_error = parse_position_file(position_path)
    position_radius_points, position_radius_error = parse_position_radius_file(position_radius_path)
    scalar_radius, radius_error = parse_radius_file(radius_path)

    centers = merge_centers(position_points, position_radius_points, scalar_radius)
    qa_status = build_qa_status(
        centers,
        width,
        height,
        position_error=position_error,
        radius_error=radius_error,
        position_radius_error=position_radius_error,
        image_error=image_error,
        config=config,
    )

    centers_csv = centers_dir / f"{image_id}_centers.csv"
    _write_csv(centers_csv, center_rows(image_id, centers), CENTER_COLUMNS)

    overlay_png = overlays_dir / f"{image_id}_position_overlay.png"
    if image is not None:
        write_position_overlay_png(overlay_png, image, image_id, centers)

    summary_row = summary_row_from_centers(
        image_id=image_id,
        centers=centers,
        width=width,
        height=height,
        has_radius=scalar_radius is not None,
        has_position_radius=bool(position_radius_points),
        qa_status=qa_status,
    )
    return {
        "summary_row": summary_row,
        "centers_csv": str(centers_csv),
        "overlay_png": str(overlay_png) if image is not None else "",
    }


def parse_position_file(path: Path) -> tuple[list[dict[str, float]], str]:
    if not path.exists():
        return [], "position_missing"
    points = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            points.append({"x": float(parts[0]), "y": float(parts[1])})
    except ValueError:
        return [], "position_parse_failed"
    return points, "" if points else "position_empty"


def parse_position_radius_file(path: Path) -> tuple[list[dict[str, float]], str]:
    if not path.exists():
        return [], "positionRadius_missing"
    points = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            points.append({"x": float(parts[0]), "y": float(parts[1]), "radius": float(parts[2])})
    except ValueError:
        return [], "positionRadius_parse_failed"
    return points, "" if points else "positionRadius_empty"


def parse_radius_file(path: Path) -> tuple[float | None, str]:
    if not path.exists():
        return None, "radius_missing"
    try:
        values = [float(part) for part in path.read_text(encoding="utf-8", errors="ignore").split()]
    except ValueError:
        return None, "radius_parse_failed"
    if not values:
        return None, "radius_empty"
    return values[0], ""


def merge_centers(
    position_points: list[dict[str, float]],
    position_radius_points: list[dict[str, float]],
    scalar_radius: float | None,
) -> list[dict[str, float]]:
    if position_radius_points and len(position_radius_points) == len(position_points):
        return [
            {"x": point["x"], "y": point["y"], "radius": point.get("radius", scalar_radius or math.nan)}
            for point in position_radius_points
        ]
    centers = []
    for point in position_points:
        centers.append({"x": point["x"], "y": point["y"], "radius": scalar_radius or math.nan})
    return centers


def build_qa_status(
    centers: list[dict[str, float]],
    width: int,
    height: int,
    *,
    position_error: str,
    radius_error: str,
    position_radius_error: str,
    image_error: str,
    config: dict[str, Any],
) -> str:
    problems = []
    if image_error:
        problems.append(image_error)
    if position_error:
        problems.append(position_error)
    if not centers:
        problems.append("no_centers")
    if len(centers) < int(config.get("qa", {}).get("min_centers", 6)):
        problems.append("few_centers")
    out_of_bounds = out_of_bounds_count(centers, width, height)
    if out_of_bounds:
        problems.append(f"coordinate_out_of_bounds:{out_of_bounds}")
    swapped_out_of_bounds = out_of_bounds_count_xy_swapped(centers, width, height)
    if out_of_bounds and swapped_out_of_bounds < out_of_bounds:
        problems.append("possible_xy_swap")
    if radius_error:
        problems.append(radius_error)
    if position_radius_error and "missing" not in position_radius_error:
        problems.append(position_radius_error)
    if not problems:
        return "pass"
    if "no_centers" in problems or position_error.endswith("parse_failed"):
        return "fail:" + ";".join(problems)
    return "warning:" + ";".join(problems)


def out_of_bounds_count(centers: list[dict[str, float]], width: int, height: int) -> int:
    return sum(
        1
        for center in centers
        if center["x"] < 0 or center["x"] >= width or center["y"] < 0 or center["y"] >= height
    )


def out_of_bounds_count_xy_swapped(centers: list[dict[str, float]], width: int, height: int) -> int:
    return sum(
        1
        for center in centers
        if center["y"] < 0 or center["y"] >= width or center["x"] < 0 or center["x"] >= height
    )


def center_rows(image_id: str, centers: list[dict[str, float]]) -> list[dict[str, str]]:
    rows = []
    for atom_index, center in enumerate(centers, start=1):
        radius = center.get("radius", math.nan)
        rows.append(
            {
                "image_id": image_id,
                "atom_id": str(atom_index),
                "x": f"{center['x']:.6f}",
                "y": f"{center['y']:.6f}",
                "radius": "" if math.isnan(radius) else f"{radius:.6f}",
                "source": SOURCE_NAME,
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
    qa_status: str,
) -> dict[str, str]:
    xs = [center["x"] for center in centers]
    ys = [center["y"] for center in centers]
    radii = [center["radius"] for center in centers if not math.isnan(center.get("radius", math.nan))]
    return {
        "image_id": image_id,
        "n_centers": str(len(centers)),
        "width": str(width),
        "height": str(height),
        "has_radius": _bool_text(has_radius),
        "has_position_radius": _bool_text(has_position_radius),
        "mean_radius": "" if not radii else f"{sum(radii) / len(radii):.6f}",
        "min_x": "" if not xs else f"{min(xs):.6f}",
        "max_x": "" if not xs else f"{max(xs):.6f}",
        "min_y": "" if not ys else f"{min(ys):.6f}",
        "max_y": "" if not ys else f"{max(ys):.6f}",
        "qa_status": qa_status,
    }


def write_position_overlay_png(
    path: Path,
    image: dict[str, Any],
    image_id: str,
    centers: list[dict[str, float]],
) -> None:
    width = int(image["width"])
    height = int(image["height"])
    pixels = [
        [[value, value, value] for value in row]
        for row in image["pixels"]
    ]
    draw_title_band(pixels, f"ID {image_id} N {len(centers)}")
    for center in centers:
        radius = center.get("radius", math.nan)
        if math.isnan(radius):
            draw_filled_circle(pixels, center["x"], center["y"], 2.0, [255, 0, 0])
        else:
            draw_circle_outline(pixels, center["x"], center["y"], max(1.5, radius), [255, 0, 0])
            draw_filled_circle(pixels, center["x"], center["y"], 1.4, [255, 0, 0])
    write_rgb_png(path, pixels, width, height)


def draw_title_band(pixels: list[list[list[int]]], text: str) -> None:
    width = len(pixels[0])
    band_height = min(12, len(pixels))
    for y in range(band_height):
        for x in range(width):
            value = int(pixels[y][x][0] * 0.35)
            pixels[y][x] = [value, value, value]
    draw_text(pixels, 2, 2, text.upper(), [255, 255, 0])


def draw_text(pixels: list[list[list[int]]], x0: int, y0: int, text: str, color: list[int]) -> None:
    cursor = x0
    for char in text:
        if char == " ":
            cursor += 4
            continue
        glyph = FONT_3X5.get(char)
        if glyph:
            for y, row in enumerate(glyph):
                for x, value in enumerate(row):
                    if value == "1":
                        set_pixel(pixels, cursor + x, y0 + y, color)
        cursor += 4


FONT_3X5 = {
    "0": ["111", "101", "101", "101", "111"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"],
    "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"],
    "7": ["111", "001", "010", "010", "010"],
    "8": ["111", "101", "111", "101", "111"],
    "9": ["111", "101", "111", "001", "111"],
    "I": ["111", "010", "010", "010", "111"],
    "D": ["110", "101", "101", "101", "110"],
    "N": ["101", "111", "111", "111", "101"],
}


def draw_filled_circle(
    pixels: list[list[list[int]]], cx: float, cy: float, radius: float, color: list[int]
) -> None:
    height = len(pixels)
    width = len(pixels[0])
    r2 = radius * radius
    for y in range(max(0, int(cy - radius)), min(height, int(cy + radius) + 1)):
        for x in range(max(0, int(cx - radius)), min(width, int(cx + radius) + 1)):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                set_pixel(pixels, x, y, color)


def draw_circle_outline(
    pixels: list[list[list[int]]], cx: float, cy: float, radius: float, color: list[int]
) -> None:
    height = len(pixels)
    width = len(pixels[0])
    inner = max(0.0, radius - 0.8) ** 2
    outer = (radius + 0.8) ** 2
    for y in range(max(0, int(cy - radius - 1)), min(height, int(cy + radius + 2))):
        for x in range(max(0, int(cx - radius - 1)), min(width, int(cx + radius + 2))):
            dist2 = (x - cx) ** 2 + (y - cy) ** 2
            if inner <= dist2 <= outer:
                set_pixel(pixels, x, y, color)


def set_pixel(pixels: list[list[list[int]]], x: int, y: int, color: list[int]) -> None:
    if 0 <= y < len(pixels) and 0 <= x < len(pixels[0]):
        pixels[y][x] = color[:]


def write_rgb_png(path: Path, pixels: list[list[list[int]]], width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            row.extend(pixels[y][x])
        rows.append(bytes(row))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    payload = zlib.compress(b"".join(rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", payload)
        + _png_chunk(b"IEND", b"")
    )


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def _write_qa_markdown(
    path: Path,
    summary_rows: list[dict[str, str]],
    centers_files: list[str],
    overlay_files: list[str],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    warning_rows = [row for row in summary_rows if row["qa_status"] != "pass"]
    text = f"""# Stage 2 Position Centers QA

## Scope
The current mainline uses TEM ImageNet v1.3 position files as oracle atom
centers. This is an engineering substitute for the paper's multi-scale U-Net
atom localization module.

This isolates localization error so the project can prioritize reproducing
Delaunay graph construction, graph sample extraction, and later EGNN experiments.

## Label Policy
- position files are atom center references for localization.
- position files are not defect / normal / vacancy graph classification labels.
- later graph classification can only use synthetic labels, weak labels, or
  additional manual labels; it must not claim true defect labels.

## Results
- processed_images: {len(summary_rows)}
- centers_dir: {config["outputs"]["centers_dir"]}
- overlays_dir: {config["outputs"]["overlays_dir"]}
- summary_csv: {config["outputs"]["summary_csv"]}
- warning_or_fail_count: {len(warning_rows)}

## Per-Image QA
| image_id | n_centers | qa_status |
| --- | ---: | --- |
"""
    for row in summary_rows:
        text += f"| {row['image_id']} | {row['n_centers']} | {row['qa_status']} |\n"
    text += "\n## Generated Files\n"
    for centers_file in centers_files:
        text += f"- centers: {centers_file}\n"
    for overlay_file in overlay_files:
        text += f"- overlay: {overlay_file}\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _append_ara_documents(config: dict[str, Any], summary_rows: list[dict[str, str]]) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    image_count = len(summary_rows)
    warning_count = sum(row["qa_status"] != "pass" for row in summary_rows)
    point_summary = ", ".join(f"{row['image_id']}:{row['n_centers']}" for row in summary_rows)
    section = f"""

## Stage 2 Position Centers - {timestamp}

### Goal
Use TEM ImageNet v1.3 position files as oracle atom centers and prepare standard
center CSV files plus overlay QA for downstream Delaunay graph construction.

### Rationale
This is an engineering substitute for the original paper's multi-scale U-Net
atom localization module. It isolates localization error so graph construction,
graph sample extraction, and later EGNN reproduction can be developed first.

### Results
- processed_images: {image_count}
- warning_or_fail_count: {warning_count}
- centers_dir: {config["outputs"]["centers_dir"]}
- overlays_dir: {config["outputs"]["overlays_dir"]}
- summary_csv: {config["outputs"]["summary_csv"]}
- qa_md: {config["outputs"]["qa_md"]}
- point_counts: {point_summary}

### Label Boundary
Position files are atom center references only. They are not defect / normal /
vacancy graph classification labels. Later graph classification must use weak
labels, synthetic labels, or additional manual graph labels.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["atom_localization"]),
        "# atom-localization\n",
        f"""

## Stage 2 Position Centers
- Current mainline uses TEM ImageNet position files as oracle atom centers.
- This replaces U-Net atom localization for the first engineering reproduction
  pass.
- Generated centers CSV files live in {config["outputs"]["centers_dir"]}.
- Generated overlay QA PNG files live in {config["outputs"]["overlays_dir"]}.
- Position files are not graph classification labels.
""",
    )
    _update_task_graph(Path(ara["task_graph_path"]))


def _append_text(path: Path, default_header: str, section: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else default_header
    path.write_text(existing + section, encoding="utf-8", newline="\n")


def _update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "version: 1\nproject: TEM-Graph-ARA-Repro\nstatus: stage2_position_complete\n",
            encoding="utf-8",
            newline="\n",
        )
        return
    text = path.read_text(encoding="utf-8")
    text = text.replace("status: stage1_complete", "status: stage2_position_complete", 1)
    text = text.replace(
        "  - id: stage2_atom_localization\n    title: Atom localization and overlay QA\n    status: pending",
        "  - id: stage2_atom_localization\n    title: Position-file atom centers and overlay QA\n    status: completed",
    )
    if "outputs/stage2/position_centers_summary.csv" not in text:
        text = text.replace(
            "  - id: stage2_atom_localization\n    title: Position-file atom centers and overlay QA\n    status: completed",
            "  - id: stage2_atom_localization\n    title: Position-file atom centers and overlay QA\n    status: completed\n    outputs:\n      - outputs/stage2/position_centers_summary.csv\n      - outputs/stage2/stage2_position_qa.md\n      - outputs/stage2/position_centers\n      - outputs/stage2/position_overlays",
        )
    path.write_text(text, encoding="utf-8", newline="\n")


def _resolve_existing_path(csv_path: str, fallback: Path) -> Path:
    if csv_path and Path(csv_path).exists():
        return Path(csv_path)
    return fallback


def _selected_dimensions(selected: dict[str, str]) -> tuple[int, int]:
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


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare atom centers from TEM ImageNet positions")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    summary = prepare_position_centers(args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
