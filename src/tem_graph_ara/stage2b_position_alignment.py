"""Diagnose TEM ImageNet position coordinate alignment against selected images."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Any

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage1_rescreen_candidates import read_png_grayscale
from tem_graph_ara.stage2_position_centers import (
    draw_filled_circle,
    draw_text,
    set_pixel,
    write_rgb_png,
)


TRANSFORM_NAMES = [
    "raw_xy",
    "swapped_yx",
    "raw_xy_minus1",
    "swapped_yx_minus1",
    "flip_y",
    "flip_x",
    "swapped_flip_y",
    "swapped_flip_x",
]

SCORE_COLUMNS = [
    "image_id",
    "transform_name",
    "n_points",
    "n_in_bounds",
    "mean_local_max",
    "mean_local_mean",
    "mean_local_min",
    "mean_random_local_max",
    "mean_random_local_mean",
    "score_bright",
    "score_dark",
    "notes",
]

PREVIEW_COLUMNS = [
    "image_id",
    "raw_line",
    "parsed_values",
    "n_values",
    "interpretation_notes",
]


def run_alignment_diagnostic(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    selected_rows = _read_csv(Path(config["inputs"]["selected_images_csv"]))
    overlays_dir = Path(config["outputs"]["overlays_dir"])
    overlays_dir.mkdir(parents=True, exist_ok=True)

    all_score_rows: list[dict[str, str]] = []
    all_preview_rows: list[dict[str, str]] = []
    image_summaries: list[dict[str, str]] = []
    html_files: list[str] = []
    png_files: list[str] = []

    for selected in selected_rows:
        result = process_selected_image(selected, config, overlays_dir, seed)
        all_score_rows.extend(result["score_rows"])
        all_preview_rows.extend(result["preview_rows"])
        image_summaries.append(result["summary_row"])
        if result["html_path"]:
            html_files.append(result["html_path"])
        if result["png_path"]:
            png_files.append(result["png_path"])

    alignment_scores_csv = Path(config["outputs"]["alignment_scores_csv"])
    preview_csv = Path(config["outputs"]["position_file_preview_csv"])
    report_md = Path(config["outputs"]["report_md"])
    _write_csv(alignment_scores_csv, all_score_rows, SCORE_COLUMNS)
    _write_csv(preview_csv, all_preview_rows, PREVIEW_COLUMNS)
    _write_report(report_md, image_summaries, all_score_rows, config)
    _append_ara_documents(config, image_summaries, all_score_rows)

    return {
        "processed_images": len(selected_rows),
        "alignment_scores_csv": str(alignment_scores_csv),
        "position_file_preview_csv": str(preview_csv),
        "report_md": str(report_md),
        "html_files": html_files,
        "png_files": png_files,
        "likely_transforms": {
            row["image_id"]: row["recommended_transform"] for row in image_summaries
        },
    }


def process_selected_image(
    selected: dict[str, str],
    config: dict[str, Any],
    overlays_dir: Path,
    seed: int,
) -> dict[str, Any]:
    image_id = selected["image_id"]
    image_path = _resolve_existing_path(
        selected.get("image_path", ""), Path(config["inputs"]["images_dir"]) / f"{image_id}.png"
    )
    position_path = _resolve_existing_path(
        selected.get("position_path", ""),
        Path(config["inputs"]["position_dir"]) / f"{image_id}.txt",
    )
    position_radius_path = _resolve_existing_path(
        selected.get("position_radius_path", "") or selected.get("positionRadius_path", ""),
        Path(config["inputs"]["positionRadius_dir"]) / f"{image_id}.txt",
    )
    centers_path = Path(config["inputs"]["centers_dir"]) / f"{image_id}_centers.csv"

    image, image_notes = _read_image_or_dimensions(image_path, selected)
    width = int(image["width"])
    height = int(image["height"])
    position_records, preview_rows, position_notes = parse_position_file(
        position_path, image_id
    )
    position_radius_records, position_radius_notes = parse_numeric_file(position_radius_path)
    centers_count, centers_notes = read_centers_count(centers_path)

    base_notes = consistency_notes(
        image_id=image_id,
        image_path=image_path,
        position_path=position_path,
        position_radius_path=position_radius_path,
        position_records=position_records,
        position_radius_records=position_radius_records,
        centers_count=centers_count,
        image_notes=image_notes,
        position_notes=position_notes,
        position_radius_notes=position_radius_notes,
        centers_notes=centers_notes,
        width=width,
        height=height,
    )

    local_radius = int(config.get("diagnostic", {}).get("local_radius", 3))
    random_points = int(config.get("diagnostic", {}).get("random_points", 512))
    score_rows: list[dict[str, str]] = []
    transformed_by_name: dict[str, list[tuple[float, float]]] = {}
    random_background_seed = stable_seed(seed, image_id, "random_background")
    for transform_name in TRANSFORM_NAMES:
        transformed = apply_transform(position_records, transform_name, width, height)
        transformed_by_name[transform_name] = transformed
        row = score_transform(
            image_id=image_id,
            transform_name=transform_name,
            image=image,
            points=transformed,
            local_radius=local_radius,
            random_points=random_points,
            seed=random_background_seed,
            base_notes=base_notes,
        )
        score_rows.append(row)

    html_path = overlays_dir / f"{image_id}_alignment_compare.html"
    png_path = overlays_dir / f"{image_id}_alignment_compare.png"
    write_alignment_compare_html(
        html_path, image_path, image_id, width, height, score_rows, transformed_by_name, config
    )
    write_alignment_compare_png(
        png_path, image, image_id, score_rows, transformed_by_name, config
    )

    summary_row = build_image_summary(
        image_id=image_id,
        width=width,
        height=height,
        position_count=len(position_records),
        centers_count=centers_count,
        score_rows=score_rows,
        notes=base_notes,
        config=config,
    )
    return {
        "score_rows": score_rows,
        "preview_rows": preview_rows,
        "summary_row": summary_row,
        "html_path": str(html_path),
        "png_path": str(png_path),
    }


def parse_position_file(
    path: Path, image_id: str
) -> tuple[list[dict[str, float]], list[dict[str, str]], list[str]]:
    records, notes = parse_numeric_file(path)
    preview_rows: list[dict[str, str]] = []
    if not path.exists():
        return [], [
            {
                "image_id": image_id,
                "raw_line": "",
                "parsed_values": "[]",
                "n_values": "0",
                "interpretation_notes": "position_file_missing",
            }
        ], ["position_file_missing"]

    raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for raw_line in raw_lines[:10]:
        values = _parse_numeric_line(raw_line)
        preview_rows.append(
            {
                "image_id": image_id,
                "raw_line": raw_line,
                "parsed_values": json.dumps(values),
                "n_values": str(len(values)),
                "interpretation_notes": "needs_coordinate_alignment_confirmation"
                if len(values) >= 2
                else "not_enough_numeric_columns",
            }
        )
    return records, preview_rows, notes


def parse_numeric_file(path: Path) -> tuple[list[dict[str, float]], list[str]]:
    if not path.exists():
        return [], ["missing"]
    records: list[dict[str, float]] = []
    bad_lines = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        values = _parse_numeric_line(line)
        if len(values) < 2:
            if line.strip():
                bad_lines += 1
            continue
        record = {"col1": values[0], "col2": values[1]}
        if len(values) >= 3:
            record["radius"] = values[2]
        records.append(record)
    notes = []
    if bad_lines:
        notes.append(f"bad_numeric_lines:{bad_lines}")
    if not records:
        notes.append("empty_or_unparseable")
    return records, notes


def _parse_numeric_line(line: str) -> list[float]:
    values: list[float] = []
    for token in line.replace(",", " ").split():
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def apply_transform(
    records: list[dict[str, float]], transform_name: str, width: int, height: int
) -> list[tuple[float, float]]:
    transformed: list[tuple[float, float]] = []
    for record in records:
        a = record["col1"]
        b = record["col2"]
        if transform_name == "raw_xy":
            x, y = a, b
        elif transform_name == "swapped_yx":
            x, y = b, a
        elif transform_name == "raw_xy_minus1":
            x, y = a - 1.0, b - 1.0
        elif transform_name == "swapped_yx_minus1":
            x, y = b - 1.0, a - 1.0
        elif transform_name == "flip_y":
            x, y = a, height - 1.0 - b
        elif transform_name == "flip_x":
            x, y = width - 1.0 - a, b
        elif transform_name == "swapped_flip_y":
            x, y = b, height - 1.0 - a
        elif transform_name == "swapped_flip_x":
            x, y = width - 1.0 - b, a
        else:
            raise ValueError(f"unknown_transform:{transform_name}")
        transformed.append((x, y))
    return transformed


def score_transform(
    *,
    image_id: str,
    transform_name: str,
    image: dict[str, Any],
    points: list[tuple[float, float]],
    local_radius: int,
    random_points: int,
    seed: int,
    base_notes: list[str],
) -> dict[str, str]:
    width = int(image["width"])
    height = int(image["height"])
    in_bounds = [(x, y) for x, y in points if 0 <= x < width and 0 <= y < height]
    local_stats = [
        local_window_stats(image["pixels"], width, height, x, y, local_radius)
        for x, y in in_bounds
    ]
    random_count = min(max(len(in_bounds), 1), max(1, random_points))
    random_stats = [
        local_window_stats(image["pixels"], width, height, x, y, local_radius)
        for x, y in generate_random_points(width, height, random_count, seed)
    ]
    mean_local_max = _mean([item["max"] for item in local_stats])
    mean_local_mean = _mean([item["mean"] for item in local_stats])
    mean_local_min = _mean([item["min"] for item in local_stats])
    mean_random_local_max = _mean([item["max"] for item in random_stats])
    mean_random_local_mean = _mean([item["mean"] for item in random_stats])
    score_bright = ((mean_local_max + mean_local_mean) / 2.0) - mean_random_local_mean
    score_dark = mean_random_local_mean - ((mean_local_min + mean_local_mean) / 2.0)
    notes = list(base_notes)
    if len(in_bounds) < len(points):
        notes.append(f"out_of_bounds:{len(points) - len(in_bounds)}")
    if not in_bounds and points:
        notes.append("all_points_out_of_bounds")
    notes.extend(transform_basis_notes(transform_name, points, width, height))
    return {
        "image_id": image_id,
        "transform_name": transform_name,
        "n_points": str(len(points)),
        "n_in_bounds": str(len(in_bounds)),
        "mean_local_max": _fmt(mean_local_max),
        "mean_local_mean": _fmt(mean_local_mean),
        "mean_local_min": _fmt(mean_local_min),
        "mean_random_local_max": _fmt(mean_random_local_max),
        "mean_random_local_mean": _fmt(mean_random_local_mean),
        "score_bright": _fmt(score_bright),
        "score_dark": _fmt(score_dark),
        "notes": ";".join(dict.fromkeys(notes)),
    }


def local_window_stats(
    pixels: list[bytearray], width: int, height: int, x: float, y: float, radius: int
) -> dict[str, float]:
    xi = int(round(x))
    yi = int(round(y))
    values = []
    for yy in range(max(0, yi - radius), min(height, yi + radius + 1)):
        row = pixels[yy]
        for xx in range(max(0, xi - radius), min(width, xi + radius + 1)):
            values.append(row[xx])
    if not values:
        return {"max": math.nan, "mean": math.nan, "min": math.nan}
    return {
        "max": float(max(values)),
        "mean": sum(values) / len(values),
        "min": float(min(values)),
    }


def generate_random_points(
    width: int, height: int, count: int, seed: int
) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    if width <= 0 or height <= 0:
        return []
    return [
        (rng.uniform(0, max(width - 1, 0)), rng.uniform(0, max(height - 1, 0)))
        for _ in range(count)
    ]


def stable_seed(base_seed: int, image_id: str, transform_name: str) -> int:
    token = image_id + ":" + transform_name
    return base_seed + sum((index + 1) * ord(char) for index, char in enumerate(token))


def consistency_notes(
    *,
    image_id: str,
    image_path: Path,
    position_path: Path,
    position_radius_path: Path,
    position_records: list[dict[str, float]],
    position_radius_records: list[dict[str, float]],
    centers_count: int,
    image_notes: list[str],
    position_notes: list[str],
    position_radius_notes: list[str],
    centers_notes: list[str],
    width: int,
    height: int,
) -> list[str]:
    notes: list[str] = []
    notes.extend(image_notes)
    if not image_path.exists():
        notes.append("image_file_missing")
    if image_path.exists() and image_path.stem != image_id:
        notes.append(f"image_name_mismatch:{image_path.stem}")
    if not position_path.exists():
        notes.append("selected_position_path_missing")
    elif position_path.stem != image_id:
        notes.append(f"position_name_mismatch:{position_path.stem}")
    if position_notes:
        notes.extend(f"position_{item}" for item in position_notes)
    if position_radius_notes and "missing" not in position_radius_notes:
        notes.extend(f"positionRadius_{item}" for item in position_radius_notes)
    if centers_notes:
        notes.extend(centers_notes)
    if centers_count >= 0 and centers_count != len(position_records):
        notes.append(f"position_centers_count_mismatch:{len(position_records)}:{centers_count}")
    if position_radius_path.exists():
        if len(position_radius_records) != len(position_records):
            notes.append(
                f"positionRadius_count_mismatch:{len(position_radius_records)}:{len(position_records)}"
            )
        elif not first_two_columns_match(position_records, position_radius_records):
            notes.append("positionRadius_xy_columns_differ_from_position")
    notes.extend(range_basis_notes(position_records, width, height))
    return notes


def first_two_columns_match(
    left: list[dict[str, float]], right: list[dict[str, float]], tolerance: float = 1e-6
) -> bool:
    for left_item, right_item in zip(left, right):
        if abs(left_item["col1"] - right_item["col1"]) > tolerance:
            return False
        if abs(left_item["col2"] - right_item["col2"]) > tolerance:
            return False
    return True


def range_basis_notes(
    records: list[dict[str, float]], width: int, height: int
) -> list[str]:
    if not records:
        return []
    xs = [record["col1"] for record in records]
    ys = [record["col2"] for record in records]
    notes: list[str] = []
    if min(xs) >= 1.0 and min(ys) >= 1.0:
        notes.append("raw_range_no_zero_values_possible_1_based")
    if max(xs) <= width and max(ys) <= height and (max(xs) >= width or max(ys) >= height):
        notes.append("raw_range_touches_image_size_possible_1_based")
    if max(xs) > width * 1.2 or max(ys) > height * 1.2:
        notes.append("raw_range_exceeds_image_size_possible_scale_or_mismatch")
    raw_oob = out_of_bounds_count([(x, y) for x, y in zip(xs, ys)], width, height)
    swapped_oob = out_of_bounds_count([(y, x) for x, y in zip(xs, ys)], width, height)
    if swapped_oob < raw_oob:
        notes.append(f"xy_swap_reduces_oob:{raw_oob}:{swapped_oob}")
    minus1_oob = out_of_bounds_count([(x - 1.0, y - 1.0) for x, y in zip(xs, ys)], width, height)
    if minus1_oob < raw_oob:
        notes.append(f"minus1_reduces_oob:{raw_oob}:{minus1_oob}")
    return notes


def transform_basis_notes(
    transform_name: str, points: list[tuple[float, float]], width: int, height: int
) -> list[str]:
    if not points:
        return []
    oob = out_of_bounds_count(points, width, height)
    notes = []
    if oob == 0:
        notes.append("transform_all_points_in_bounds")
    elif oob == len(points):
        notes.append("transform_all_points_out_of_bounds")
    return notes


def out_of_bounds_count(points: list[tuple[float, float]], width: int, height: int) -> int:
    return sum(1 for x, y in points if x < 0 or x >= width or y < 0 or y >= height)


def build_image_summary(
    *,
    image_id: str,
    width: int,
    height: int,
    position_count: int,
    centers_count: int,
    score_rows: list[dict[str, str]],
    notes: list[str],
    config: dict[str, Any],
) -> dict[str, str]:
    min_score = float(config.get("diagnostic", {}).get("min_decisive_score", 8.0))
    min_fraction = float(config.get("diagnostic", {}).get("min_in_bounds_fraction", 0.85))
    ranked = sorted(score_rows, key=_rank_score_row, reverse=True)
    best = ranked[0] if ranked else {}
    best_fraction = (
        _safe_int(best.get("n_in_bounds")) / max(_safe_int(best.get("n_points")), 1)
        if best
        else 0.0
    )
    bright_top = max(score_rows, key=lambda row: _safe_float(row["score_bright"])) if score_rows else {}
    dark_top = max(score_rows, key=lambda row: _safe_float(row["score_dark"])) if score_rows else {}
    best_score = _rank_score_row(best) if best else math.nan
    if not best:
        status = "failed_no_scores"
        recommended = ""
    elif best_fraction < min_fraction:
        status = "needs_manual_review_low_in_bounds"
        recommended = best["transform_name"]
    elif best_score < min_score:
        status = "needs_manual_review_low_contrast_score"
        recommended = best["transform_name"]
    else:
        status = "candidate_transform"
        recommended = best["transform_name"]
    return {
        "image_id": image_id,
        "width": str(width),
        "height": str(height),
        "position_count": str(position_count),
        "centers_count": str(centers_count),
        "recommended_transform": recommended,
        "recommendation_status": status,
        "best_score": _fmt(best_score),
        "best_in_bounds_fraction": _fmt(best_fraction),
        "bright_top_transform": bright_top.get("transform_name", ""),
        "bright_top_score": bright_top.get("score_bright", ""),
        "dark_top_transform": dark_top.get("transform_name", ""),
        "dark_top_score": dark_top.get("score_dark", ""),
        "notes": ";".join(dict.fromkeys(notes)),
    }


def _rank_score_row(row: dict[str, str]) -> float:
    if not row:
        return -math.inf
    n_points = max(_safe_int(row.get("n_points")), 1)
    in_bounds = _safe_int(row.get("n_in_bounds"))
    coverage = in_bounds / n_points
    contrast_score = max(_safe_float(row.get("score_bright")), _safe_float(row.get("score_dark")))
    return contrast_score * coverage


def write_alignment_compare_html(
    path: Path,
    image_path: Path,
    image_id: str,
    width: int,
    height: int,
    score_rows: list[dict[str, str]],
    transformed_by_name: dict[str, list[tuple[float, float]]],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    max_points = int(config.get("diagnostic", {}).get("max_overlay_points", 500))
    image_uri = image_path.resolve().as_uri() if image_path.exists() else ""
    cards = []
    for row in score_rows:
        transform_name = row["transform_name"]
        circles = []
        for x, y in transformed_by_name.get(transform_name, [])[:max_points]:
            if 0 <= x < width and 0 <= y < height:
                circles.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="2.2" />')
        caption = html.escape(
            f"{transform_name} | in_bounds={row['n_in_bounds']}/{row['n_points']} | "
            f"bright={row['score_bright']} | dark={row['score_dark']} | "
            f"mean={row['mean_local_mean']}"
        )
        cards.append(
            f"<figure><div class=\"overlay\"><img src=\"{image_uri}\" alt=\"{caption}\">"
            f"<svg viewBox=\"0 0 {width} {height}\" preserveAspectRatio=\"none\">"
            + "".join(circles)
            + f"</svg></div><figcaption>{caption}</figcaption></figure>"
        )
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Stage 2b Alignment Compare {html.escape(image_id)}</title>
<style>
body {{ font-family: Georgia, serif; margin: 24px; background: #f6f0e5; color: #1a1814; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; }}
figure {{ margin: 0; padding: 12px; background: #fffaf1; border: 1px solid #d2b98e; }}
.overlay {{ position: relative; width: 100%; }}
.overlay img {{ display: block; width: 100%; image-rendering: auto; background: #111; }}
.overlay svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
circle {{ fill: #ff2d20; stroke: #fff2e0; stroke-width: 0.8; vector-effect: non-scaling-stroke; }}
figcaption {{ margin-top: 8px; font-size: 13px; line-height: 1.35; }}
code {{ background: #efe3cc; padding: 1px 4px; }}
</style>
</head>
<body>
<h1>Stage 2b Position Alignment Compare: {html.escape(image_id)}</h1>
<p>Each panel uses the original image coordinate system with an SVG viewBox of
<code>0 0 {width} {height}</code>. Red points are transformed TEM ImageNet
position coordinates. These overlays are diagnostics, not defect labels.</p>
<div class="grid">
{chr(10).join(cards)}
</div>
</body>
</html>
""",
        encoding="utf-8",
        newline="\n",
    )


def write_alignment_compare_png(
    path: Path,
    image: dict[str, Any],
    image_id: str,
    score_rows: list[dict[str, str]],
    transformed_by_name: dict[str, list[tuple[float, float]]],
    config: dict[str, Any],
) -> None:
    width = int(image["width"])
    height = int(image["height"])
    cols = 4
    rows = 2
    gap = 4
    panel_w = width
    panel_h = height
    sheet_w = cols * panel_w + (cols - 1) * gap
    sheet_h = rows * panel_h + (rows - 1) * gap
    sheet = [[[245, 240, 228] for _ in range(sheet_w)] for _ in range(sheet_h)]
    max_points = int(config.get("diagnostic", {}).get("max_overlay_points", 500))
    by_name = {row["transform_name"]: row for row in score_rows}
    for index, transform_name in enumerate(TRANSFORM_NAMES):
        col = index % cols
        row = index // cols
        x0 = col * (panel_w + gap)
        y0 = row * (panel_h + gap)
        paste_grayscale_panel(sheet, image, x0, y0)
        points = transformed_by_name.get(transform_name, [])
        for x, y in points[:max_points]:
            if 0 <= x < width and 0 <= y < height:
                draw_filled_circle_offset(sheet, x0, y0, x, y, 2.0, [255, 0, 0])
        draw_panel_band(sheet, x0, y0, panel_w, f"ID {image_id} N {index + 1}")
        if by_name.get(transform_name, {}).get("n_in_bounds") == "0":
            draw_panel_border(sheet, x0, y0, panel_w, panel_h, [255, 120, 0])
    write_rgb_png(path, sheet, sheet_w, sheet_h)


def paste_grayscale_panel(sheet: list[list[list[int]]], image: dict[str, Any], x0: int, y0: int) -> None:
    for y, row in enumerate(image["pixels"]):
        for x, value in enumerate(row):
            sheet[y0 + y][x0 + x] = [value, value, value]


def draw_filled_circle_offset(
    pixels: list[list[list[int]]],
    x_offset: int,
    y_offset: int,
    cx: float,
    cy: float,
    radius: float,
    color: list[int],
) -> None:
    draw_filled_circle(pixels, x_offset + cx, y_offset + cy, radius, color)


def draw_panel_band(
    pixels: list[list[list[int]]], x0: int, y0: int, width: int, text: str
) -> None:
    band_height = 12
    for y in range(y0, min(y0 + band_height, len(pixels))):
        for x in range(x0, min(x0 + width, len(pixels[0]))):
            value = int(pixels[y][x][0] * 0.25)
            pixels[y][x] = [value, value, value]
    draw_text(pixels, x0 + 2, y0 + 2, text.upper(), [255, 255, 0])


def draw_panel_border(
    pixels: list[list[list[int]]],
    x0: int,
    y0: int,
    width: int,
    height: int,
    color: list[int],
) -> None:
    for x in range(x0, x0 + width):
        set_pixel(pixels, x, y0, color)
        set_pixel(pixels, x, y0 + height - 1, color)
    for y in range(y0, y0 + height):
        set_pixel(pixels, x0, y, color)
        set_pixel(pixels, x0 + width - 1, y, color)


def _write_report(
    path: Path,
    image_summaries: list[dict[str, str]],
    score_rows: list[dict[str, str]],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    transform_counts: dict[str, int] = {}
    for row in image_summaries:
        transform = row["recommended_transform"] or "none"
        transform_counts[transform] = transform_counts.get(transform, 0) + 1
    counts_text = ", ".join(f"{name}:{count}" for name, count in sorted(transform_counts.items()))
    text = f"""# Stage 2b Position Alignment Diagnostic

## Scope
This diagnostic checks whether TEM ImageNet position files are correctly parsed,
matched to selected image files, and overlaid in the intended coordinate system.
It does not overwrite Stage 2 centers CSV files.

## Required Caution
- We cannot currently assume that TEM ImageNet position coordinates are already
  correctly aligned with atom columns in the selected images.
- The coordinate interpretation must be confirmed before continuing Delaunay
  graph construction or graph sample extraction.
- If none of the tested coordinate interpretations aligns, the project must
  fall back to image-based atom localization.
- Position coordinates are atom-center references only; they are not normal /
  defect / vacancy graph classification labels.

## Parameters
- seed: {config.get("seed", 42)}
- local_radius: {config.get("diagnostic", {}).get("local_radius", 3)}
- random_points: {config.get("diagnostic", {}).get("random_points", 512)}
- random background points are shared across transforms for each image
- transforms: {", ".join(TRANSFORM_NAMES)}

## Outputs
- alignment_scores_csv: {config["outputs"]["alignment_scores_csv"]}
- position_file_preview_csv: {config["outputs"]["position_file_preview_csv"]}
- alignment_overlays_dir: {config["outputs"]["overlays_dir"]}

## Transform Recommendation Counts
{counts_text}

## Per-Image Summary
| image_id | position_count | centers_count | recommended_transform | status | best_score | bright_top | dark_top | notes |
| --- | ---: | ---: | --- | --- | ---: | --- | --- | --- |
"""
    for row in image_summaries:
        text += (
            f"| {row['image_id']} | {row['position_count']} | {row['centers_count']} | "
            f"{row['recommended_transform']} | {row['recommendation_status']} | "
            f"{row['best_score']} | {row['bright_top_transform']}:{row['bright_top_score']} | "
            f"{row['dark_top_transform']}:{row['dark_top_score']} | {row['notes']} |\n"
        )
    text += """
## Score Interpretation
`score_bright` uses the average of local maximum and local mean intensity near
transformed coordinates versus a shared random local mean. `score_dark` uses the
shared random local mean versus the average of local minimum and local mean.
Both are reported because atomic-resolution TEM contrast can be bright-column or
dark-column depending on imaging conditions. These simple metrics are screening
evidence and must be checked visually in the generated overlay HTML files.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def _append_ara_documents(
    config: dict[str, Any],
    image_summaries: list[dict[str, str]],
    score_rows: list[dict[str, str]],
) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    recommended = ", ".join(
        f"{row['image_id']}:{row['recommended_transform']}/{row['recommendation_status']}"
        for row in image_summaries
    )
    section = f"""

## Stage 2b Position Alignment Diagnostic - {timestamp}

### Reason
Graph overlays showed red position points that may not sit on atom columns or
lattice points. Stage 3 and later graph/model stages are paused until position
alignment is diagnosed.

### Command
```powershell
.\\.venv\\Scripts\\python.exe scripts\\stage2b_position_alignment_diagnostic.py --config configs\\stage2b_position_alignment.yaml
```

### Parameters
- seed: {config.get("seed", 42)}
- local_radius: {config.get("diagnostic", {}).get("local_radius", 3)}
- random_points: {config.get("diagnostic", {}).get("random_points", 512)}
- random_background_shared_per_image: true
- transforms: {", ".join(TRANSFORM_NAMES)}

### Results
- processed_images: {len(image_summaries)}
- alignment_scores_csv: {config["outputs"]["alignment_scores_csv"]}
- position_file_preview_csv: {config["outputs"]["position_file_preview_csv"]}
- report_md: {config["outputs"]["report_md"]}
- overlays_dir: {config["outputs"]["overlays_dir"]}
- recommendations: {recommended}

### Guardrails
Stage 2 centers CSV files were not overwritten. Position files remain atom
center references only and are not graph classification labels. Delaunay graph
construction and graph sample extraction should not continue until coordinate
alignment is confirmed.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["atom_localization"]),
        "# atom-localization\n",
        f"""

## Stage 2b Position Alignment Diagnostic
- Reason: Stage 3 overlays suggested that red TEM ImageNet position points may
  not align with atom columns or lattice points.
- Procedure: run scripts/stage2b_position_alignment_diagnostic.py with
  configs/stage2b_position_alignment.yaml.
- Tested coordinate interpretations: {", ".join(TRANSFORM_NAMES)}.
- Outputs: {config["outputs"]["alignment_scores_csv"]},
  {config["outputs"]["position_file_preview_csv"]}, per-image overlay compare
  HTML/PNG files in {config["outputs"]["overlays_dir"]}, and
  {config["outputs"]["report_md"]}.
- Guardrail: do not proceed to Delaunay graph/sample/model stages until the
  coordinate interpretation is visually confirmed.
- If all transforms fail, switch to image-based atom localization instead of
  using TEM ImageNet position as oracle centers.
""",
    )
    _update_task_graph(Path(ara["task_graph_path"]))


def _update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            """version: 1
project: TEM-Graph-ARA-Repro
status: stage2b_position_alignment_diagnostic_complete
nodes:
  - id: stage2b_position_alignment_diagnostic
    title: Position alignment diagnostic
    status: completed
edges: []
""",
            encoding="utf-8",
            newline="\n",
        )
        return
    text = path.read_text(encoding="utf-8")
    if "status: stage2b_position_alignment_diagnostic_complete" not in text:
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if line.startswith("status: "):
                lines[index] = "status: stage2b_position_alignment_diagnostic_complete"
                break
        text = "\n".join(lines) + "\n"
    if "id: stage2b_position_alignment_diagnostic" not in text:
        marker = "  - id: stage3_delaunay_graph_construction"
        node = """  - id: stage2b_position_alignment_diagnostic
    title: Position alignment diagnostic
    status: completed
    outputs:
      - outputs/stage2b/alignment_scores.csv
      - outputs/stage2b/position_file_preview.csv
      - outputs/stage2b/stage2b_alignment_report.md
      - outputs/stage2b/alignment_overlays
"""
        text = text.replace(marker, node + marker, 1)
    text = text.replace(
        "  - id: stage3_delaunay_graph_construction\n    title: Delaunay graph construction\n    status: completed",
        "  - id: stage3_delaunay_graph_construction\n    title: Delaunay graph construction\n    status: paused_pending_position_alignment_confirmation",
        1,
    )
    text = text.replace(
        "  - from: stage2_atom_localization\n    to: stage3_delaunay_graph_construction\n",
        "",
        1,
    )
    if "  - from: stage2_atom_localization\n    to: stage2b_position_alignment_diagnostic" not in text:
        text += "  - from: stage2_atom_localization\n    to: stage2b_position_alignment_diagnostic\n"
    if "  - from: stage2b_position_alignment_diagnostic\n    to: stage3_delaunay_graph_construction" not in text:
        text += "  - from: stage2b_position_alignment_diagnostic\n    to: stage3_delaunay_graph_construction\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _read_image_or_dimensions(path: Path, selected: dict[str, str]) -> tuple[dict[str, Any], list[str]]:
    try:
        image = read_png_grayscale(path)
        return image, []
    except Exception as exc:
        width = _safe_int(selected.get("width")) or 1
        height = _safe_int(selected.get("height")) or 1
        pixels = [bytearray([0] * width) for _ in range(height)]
        return {"width": width, "height": height, "pixels": pixels}, [
            f"image_parse_failed:{exc.__class__.__name__}"
        ]


def read_centers_count(path: Path) -> tuple[int, list[str]]:
    if not path.exists():
        return -1, ["centers_file_missing"]
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return sum(1 for _ in csv.DictReader(handle)), []
    except Exception as exc:
        return -1, [f"centers_parse_failed:{exc.__class__.__name__}"]


def _resolve_existing_path(csv_path: str, fallback: Path) -> Path:
    if csv_path and Path(csv_path).exists():
        return Path(csv_path)
    return fallback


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


def _mean(values: list[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    if not finite:
        return math.nan
    return sum(finite) / len(finite)


def _safe_int(value: str | None) -> int:
    try:
        return int(value or 0)
    except ValueError:
        return 0


def _safe_float(value: str | None) -> float:
    try:
        parsed = float(value or "nan")
    except ValueError:
        return -math.inf
    if math.isnan(parsed):
        return -math.inf
    return parsed


def _fmt(value: float) -> str:
    if math.isnan(value) or math.isinf(value):
        return ""
    return f"{value:.6f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose Stage 2 position alignment")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    summary = run_alignment_diagnostic(args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
