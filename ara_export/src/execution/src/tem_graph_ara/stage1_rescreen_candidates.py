"""Stage 1 v2 candidate re-screening for clear atom-column images."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import random
import struct
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

from tem_graph_ara.stage1_data_audit import (
    assign_diversity_bins,
    build_companion_maps,
    build_manifest,
    load_config,
)


SCORE_COLUMNS = [
    "image_id",
    "image_path",
    "position_point_count",
    "image_size_bytes",
    "width",
    "height",
    "local_atom_contrast",
    "local_atom_snr",
    "global_contrast",
    "noise_to_contrast",
    "point_count_score",
    "clarity_score",
    "image_hash",
    "quality_gate_status",
    "rejection_reason",
]

CANDIDATE_COLUMNS = [
    "candidate_rank",
    "image_id",
    "image_path",
    "image_ext",
    "image_size_bytes",
    "width",
    "height",
    "position_path",
    "radius_path",
    "positionRadius_path",
    "position_point_count",
    "local_atom_contrast",
    "local_atom_snr",
    "global_contrast",
    "noise_to_contrast",
    "clarity_score",
    "image_hash",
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
    "position_point_count",
    "clarity_score",
    "local_atom_contrast",
    "local_atom_snr",
    "reviewer_decision",
    "include_in_stage2",
    "reviewer_notes",
    "manual_label_policy",
]


def run_rescreen(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    random.seed(seed)
    outputs = config["outputs"]
    selection = config.get("selection", {})
    stage1_dir = Path(outputs["stage1_dir"])
    stage1_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = _load_or_build_manifest(config)
    enriched_rows = assign_diversity_bins(manifest_rows)
    filtered_rows = _prefilter_rows(enriched_rows, selection)
    pool_rows = _quality_scoring_pool(filtered_rows, int(selection.get("max_quality_scored_images", 2400)))

    score_rows = []
    for row in pool_rows:
        score_rows.append(score_candidate(row, selection))
    _write_csv(Path(outputs["quality_scores_csv"]), score_rows, SCORE_COLUMNS)

    selected_scores = _select_best_scores(
        score_rows, int(selection.get("candidate_count", 12)), selection
    )
    candidate_rows = _build_candidate_rows(selected_scores, enriched_rows)
    review_rows = _build_review_rows(candidate_rows)

    _write_csv(Path(outputs["selected_images_candidates_csv"]), candidate_rows, CANDIDATE_COLUMNS)
    _write_csv(Path(outputs["manual_review_template_csv"]), review_rows, REVIEW_COLUMNS)
    _write_raw_contact_sheet(candidate_rows, Path(outputs["contact_sheet_html"]))
    _write_position_overlay_contact_sheet(
        candidate_rows,
        Path(outputs["position_overlay_contact_sheet_html"]),
        int(selection.get("max_overlay_points", 250)),
    )
    _append_ara_updates(config, len(manifest_rows), len(score_rows), len(candidate_rows))

    return {
        "manifest_rows": len(manifest_rows),
        "scored_rows": len(score_rows),
        "candidate_rows": len(candidate_rows),
        "selected_images_candidates_csv": str(Path(outputs["selected_images_candidates_csv"])),
        "manual_review_template_csv": str(Path(outputs["manual_review_template_csv"])),
        "contact_sheet_html": str(Path(outputs["contact_sheet_html"])),
        "position_overlay_contact_sheet_html": str(
            Path(outputs["position_overlay_contact_sheet_html"])
        ),
        "quality_scores_csv": str(Path(outputs["quality_scores_csv"])),
    }


def _load_or_build_manifest(config: dict[str, Any]) -> list[dict[str, str]]:
    outputs = config["outputs"]
    manifest_path = Path(outputs["manifest_csv"])
    if manifest_path.exists():
        return _read_csv(manifest_path)

    dataset_root = Path(config["dataset"]["root"])
    image_dir = dataset_root / config["dataset"].get("image_dir", "image")
    companion_maps = build_companion_maps(dataset_root, config["dataset"].get("companion_dirs", {}))
    accepted_exts = {
        ext.lower()
        for ext in config.get("selection", {}).get(
            "accepted_extensions", [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]
        )
    }
    rows = build_manifest(image_dir, accepted_exts, companion_maps)
    _write_csv(manifest_path, rows)
    return rows


def _prefilter_rows(rows: list[dict[str, str]], selection: dict[str, Any]) -> list[dict[str, str]]:
    min_points = int(selection.get("min_position_points", 6))
    min_size = int(selection.get("min_image_size_bytes", 6000))
    max_size = int(selection.get("max_image_size_bytes", 45000))
    filtered = []
    for row in rows:
        if row.get("has_position") != "true":
            continue
        if row.get("has_radius") != "true" and row.get("has_positionRadius") != "true":
            continue
        image_size = _safe_int(row.get("image_size_bytes"))
        if image_size < min_size or image_size > max_size:
            continue
        points = read_position_points(row)
        if len(points) < min_points:
            continue
        next_row = dict(row)
        next_row["_position_point_count"] = str(len(points))
        filtered.append(next_row)
    return filtered


def _quality_scoring_pool(rows: list[dict[str, str]], max_count: int) -> list[dict[str, str]]:
    if len(rows) <= max_count:
        return rows
    half = max(1, max_count // 2)
    selected: dict[str, dict[str, str]] = {}
    for row in _spread_pick(sorted(rows, key=lambda item: item["image_id"]), half):
        selected[row["image_id"]] = row
    for row in _spread_pick(
        sorted(rows, key=lambda item: _safe_int(item.get("image_size_bytes"))),
        max_count - len(selected),
    ):
        selected[row["image_id"]] = row
    if len(selected) < max_count:
        for row in sorted(rows, key=lambda item: item["image_id"]):
            selected.setdefault(row["image_id"], row)
            if len(selected) >= max_count:
                break
    return list(selected.values())[:max_count]


def _spread_pick(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    if count <= 0 or not rows:
        return []
    if len(rows) <= count:
        return list(rows)
    indices = sorted({round(index * (len(rows) - 1) / (count - 1)) for index in range(count)})
    return [rows[index] for index in indices]


def score_candidate(row: dict[str, str], selection: dict[str, Any]) -> dict[str, str]:
    image_path = Path(row["image_path"])
    points = read_position_points(row)
    try:
        image = read_png_grayscale(image_path)
        metrics = image_quality_metrics(image, points, selection)
        image_hash = average_hash(image)
        status, reason = _quality_gate(metrics, len(points), selection)
    except Exception as exc:
        metrics = {
            "local_atom_contrast": 0.0,
            "local_atom_snr": 0.0,
            "global_contrast": 0.0,
            "noise_to_contrast": 99.0,
            "point_count_score": 0.0,
            "clarity_score": 0.0,
        }
        image_hash = ""
        status = "fail"
        reason = f"image_decode_or_score_failed:{exc.__class__.__name__}"
    return {
        "image_id": row["image_id"],
        "image_path": row["image_path"],
        "position_point_count": str(len(points)),
        "image_size_bytes": row.get("image_size_bytes", ""),
        "width": row.get("width", ""),
        "height": row.get("height", ""),
        "local_atom_contrast": _fmt(metrics["local_atom_contrast"]),
        "local_atom_snr": _fmt(metrics["local_atom_snr"]),
        "global_contrast": _fmt(metrics["global_contrast"]),
        "noise_to_contrast": _fmt(metrics["noise_to_contrast"]),
        "point_count_score": _fmt(metrics["point_count_score"]),
        "clarity_score": _fmt(metrics["clarity_score"]),
        "image_hash": image_hash,
        "quality_gate_status": status,
        "rejection_reason": reason,
    }


def image_quality_metrics(
    image: dict[str, Any], points: list[tuple[float, float, float | None]], selection: dict[str, Any]
) -> dict[str, float]:
    pixels: list[bytearray] = image["pixels"]
    width = int(image["width"])
    height = int(image["height"])
    hist = [0] * 256
    for row in pixels:
        for value in row:
            hist[value] += 1
    p05 = _hist_percentile(hist, 0.05)
    p95 = _hist_percentile(hist, 0.95)
    global_contrast = max(0.0, (p95 - p05) / 255.0)
    neighbor_diff = _mean_neighbor_difference(pixels, width, height) / 255.0
    noise_to_contrast = neighbor_diff / max(global_contrast, 0.02)

    max_points = int(selection.get("max_points_for_score", 160))
    sampled_points = _sample_points(points, max_points)
    contrasts = []
    snrs = []
    for x, y, radius in sampled_points:
        if x < 2 or y < 2 or x > width - 3 or y > height - 3:
            continue
        center_radius = max(1.5, min(4.0, (radius or 4.0) * 0.30))
        inner = _disk_values(pixels, width, height, x, y, center_radius)
        outer = _annulus_values(pixels, width, height, x, y, center_radius * 1.6, center_radius * 3.2)
        if not inner or not outer:
            continue
        center_mean = sum(inner) / len(inner)
        outer_mean = sum(outer) / len(outer)
        outer_std = _stddev(outer)
        contrast = abs(center_mean - outer_mean) / 255.0
        snr = abs(center_mean - outer_mean) / max(outer_std, 1.0)
        contrasts.append(contrast)
        snrs.append(min(snr / 8.0, 1.0))

    local_atom_contrast = sum(contrasts) / len(contrasts) if contrasts else 0.0
    local_atom_snr = sum(snrs) / len(snrs) if snrs else 0.0
    point_count_score = min(1.0, math.log1p(len(points)) / math.log(65))
    noise_penalty = min(0.25, max(0.0, noise_to_contrast - 1.4) * 0.10)
    clarity_score = (
        0.45 * local_atom_snr
        + 0.25 * min(local_atom_contrast / 0.25, 1.0)
        + 0.15 * min(global_contrast / 0.55, 1.0)
        + 0.15 * point_count_score
        - noise_penalty
    )
    return {
        "local_atom_contrast": local_atom_contrast,
        "local_atom_snr": local_atom_snr,
        "global_contrast": global_contrast,
        "noise_to_contrast": noise_to_contrast,
        "point_count_score": point_count_score,
        "clarity_score": max(0.0, clarity_score),
    }


def _quality_gate(
    metrics: dict[str, float], point_count: int, selection: dict[str, Any]
) -> tuple[str, str]:
    min_points = int(selection.get("min_position_points", 6))
    min_local_contrast = float(selection.get("min_local_atom_contrast", 0.035))
    min_local_snr = float(selection.get("min_local_atom_snr", 0.08))
    max_noise_to_contrast = float(selection.get("max_noise_to_contrast", 3.8))
    reasons = []
    if point_count < min_points:
        reasons.append("too_few_position_points")
    if metrics["local_atom_contrast"] < min_local_contrast:
        reasons.append("low_position_local_contrast")
    if metrics["local_atom_snr"] < min_local_snr:
        reasons.append("low_position_local_snr")
    if metrics["noise_to_contrast"] > max_noise_to_contrast:
        reasons.append("noise_texture_dominant")
    if reasons:
        return "fail", ";".join(reasons)
    return "pass", "clear_atom_column_proxy"


def _select_best_scores(
    score_rows: list[dict[str, str]], candidate_count: int, selection: dict[str, Any]
) -> list[dict[str, str]]:
    pass_rows = [row for row in score_rows if row["quality_gate_status"] == "pass"]
    pool = pass_rows if len(pass_rows) >= candidate_count else score_rows
    ranked = sorted(
        pool,
        key=lambda row: (
            float(row["clarity_score"]),
            float(row["local_atom_snr"]),
            float(row["local_atom_contrast"]),
            _safe_int(row["position_point_count"]),
        ),
        reverse=True,
    )
    min_distance = int(selection.get("min_hash_hamming_distance", 10))
    selected: list[dict[str, str]] = []
    for threshold in (min_distance, max(4, min_distance // 2), 0):
        for row in ranked:
            if row in selected:
                continue
            if threshold > 0 and any(
                _hamming_hex(row.get("image_hash", ""), chosen.get("image_hash", "")) < threshold
                for chosen in selected
            ):
                continue
            selected.append(row)
            if len(selected) >= candidate_count:
                return selected
    return selected[:candidate_count]


def _build_candidate_rows(
    selected_scores: list[dict[str, str]], manifest_rows: list[dict[str, str]]
) -> list[dict[str, str]]:
    manifest_by_id = {row["image_id"]: row for row in manifest_rows}
    rows = []
    for rank, score in enumerate(selected_scores, start=1):
        source = manifest_by_id[score["image_id"]]
        rows.append(
            {
                "candidate_rank": str(rank),
                "image_id": score["image_id"],
                "image_path": score["image_path"],
                "image_ext": source.get("image_ext", ""),
                "image_size_bytes": score["image_size_bytes"],
                "width": score["width"],
                "height": score["height"],
                "position_path": source.get("position_path", ""),
                "radius_path": source.get("radius_path", ""),
                "positionRadius_path": source.get("positionRadius_path", ""),
                "position_point_count": score["position_point_count"],
                "local_atom_contrast": score["local_atom_contrast"],
                "local_atom_snr": score["local_atom_snr"],
                "global_contrast": score["global_contrast"],
                "noise_to_contrast": score["noise_to_contrast"],
                "clarity_score": score["clarity_score"],
                "image_hash": score["image_hash"],
                "diversity_size_bin": source.get("diversity_size_bin", ""),
                "diversity_area_bin": source.get("diversity_area_bin", ""),
                "selection_reason": (
                    "v2 clear-atom candidate based on companion availability, "
                    "position-local contrast/SNR, global contrast, and noise penalty; "
                    "requires manual review"
                ),
                "is_final_selected": "false",
                "manual_review_required": "true",
            }
        )
    return rows


def _build_review_rows(candidate_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    rows = []
    for row in candidate_rows:
        rows.append(
            {
                "candidate_rank": row["candidate_rank"],
                "image_id": row["image_id"],
                "image_path": row["image_path"],
                "width": row["width"],
                "height": row["height"],
                "position_point_count": row["position_point_count"],
                "clarity_score": row["clarity_score"],
                "local_atom_contrast": row["local_atom_contrast"],
                "local_atom_snr": row["local_atom_snr"],
                "reviewer_decision": "pending",
                "include_in_stage2": "pending",
                "reviewer_notes": "",
                "manual_label_policy": "weak labels are not ground truth",
            }
        )
    return rows


def read_position_points(row: dict[str, str]) -> list[tuple[float, float, float | None]]:
    position_radius_path = row.get("positionRadius_path") or ""
    if position_radius_path and Path(position_radius_path).exists():
        points = _read_xyz_like_points(Path(position_radius_path))
        if points:
            return points
    position_path = row.get("position_path") or ""
    points = _read_xyz_like_points(Path(position_path)) if position_path else []
    radius = None
    radius_path = row.get("radius_path") or ""
    if radius_path and Path(radius_path).exists():
        try:
            radius_values = [float(part) for part in Path(radius_path).read_text().split()]
            if radius_values:
                radius = radius_values[0]
        except ValueError:
            radius = None
    return [(x, y, radius) for x, y, _ in points]


def _read_xyz_like_points(path: Path) -> list[tuple[float, float, float | None]]:
    points = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            x = float(parts[0])
            y = float(parts[1])
            radius = float(parts[2]) if len(parts) >= 3 else None
            points.append((x, y, radius))
    except (OSError, ValueError):
        return []
    return points


def read_png_grayscale(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("not_png")
    offset = 8
    width = height = bit_depth = color_type = None
    palette: list[tuple[int, int, int]] = []
    idat_parts = []
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
        elif kind == b"PLTE":
            palette = [
                (payload[index], payload[index + 1], payload[index + 2])
                for index in range(0, len(payload), 3)
            ]
        elif kind == b"IDAT":
            idat_parts.append(payload)
        elif kind == b"IEND":
            break
    if bit_depth != 8 or color_type not in {0, 2, 3, 4, 6}:
        raise ValueError(f"unsupported_png_type:{bit_depth}:{color_type}")
    assert width is not None and height is not None and color_type is not None
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    stride = int(width) * channels
    decompressed = zlib.decompress(b"".join(idat_parts))
    rows = []
    previous = bytearray(stride)
    cursor = 0
    for _ in range(int(height)):
        filter_type = decompressed[cursor]
        cursor += 1
        scanline = bytearray(decompressed[cursor : cursor + stride])
        cursor += stride
        _unfilter_scanline(scanline, previous, filter_type, channels)
        rows.append(_scanline_to_gray(scanline, int(width), color_type, palette))
        previous = scanline
    return {"width": int(width), "height": int(height), "pixels": rows}


def _unfilter_scanline(
    scanline: bytearray, previous: bytearray, filter_type: int, bytes_per_pixel: int
) -> None:
    for index in range(len(scanline)):
        left = scanline[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
        up = previous[index] if previous else 0
        up_left = previous[index - bytes_per_pixel] if previous and index >= bytes_per_pixel else 0
        if filter_type == 0:
            predictor = 0
        elif filter_type == 1:
            predictor = left
        elif filter_type == 2:
            predictor = up
        elif filter_type == 3:
            predictor = (left + up) // 2
        elif filter_type == 4:
            predictor = _paeth(left, up, up_left)
        else:
            raise ValueError(f"unsupported_png_filter:{filter_type}")
        scanline[index] = (scanline[index] + predictor) & 0xFF


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _scanline_to_gray(
    scanline: bytearray, width: int, color_type: int, palette: list[tuple[int, int, int]]
) -> bytearray:
    if color_type == 0:
        return scanline
    gray = bytearray(width)
    if color_type == 2:
        for x in range(width):
            index = x * 3
            gray[x] = (scanline[index] + scanline[index + 1] + scanline[index + 2]) // 3
    elif color_type == 3:
        for x in range(width):
            palette_index = scanline[x]
            if palette_index < len(palette):
                r, g, b = palette[palette_index]
                gray[x] = (r + g + b) // 3
            else:
                gray[x] = 0
    elif color_type == 4:
        for x in range(width):
            gray[x] = scanline[x * 2]
    elif color_type == 6:
        for x in range(width):
            index = x * 4
            gray[x] = (scanline[index] + scanline[index + 1] + scanline[index + 2]) // 3
    return gray


def _hist_percentile(hist: list[int], fraction: float) -> int:
    total = sum(hist)
    target = total * fraction
    running = 0
    for value, count in enumerate(hist):
        running += count
        if running >= target:
            return value
    return 255


def _mean_neighbor_difference(pixels: list[bytearray], width: int, height: int) -> float:
    total = 0
    count = 0
    for y in range(0, height, 2):
        row = pixels[y]
        for x in range(1, width, 2):
            total += abs(row[x] - row[x - 1])
            count += 1
    for y in range(1, height, 2):
        row = pixels[y]
        prev = pixels[y - 1]
        for x in range(0, width, 2):
            total += abs(row[x] - prev[x])
            count += 1
    return total / max(count, 1)


def _sample_points(
    points: list[tuple[float, float, float | None]], max_points: int
) -> list[tuple[float, float, float | None]]:
    if len(points) <= max_points:
        return points
    indices = sorted({round(index * (len(points) - 1) / (max_points - 1)) for index in range(max_points)})
    return [points[index] for index in indices]


def _disk_values(
    pixels: list[bytearray], width: int, height: int, cx: float, cy: float, radius: float
) -> list[int]:
    values = []
    r2 = radius * radius
    for y in range(max(0, int(cy - radius)), min(height, int(cy + radius) + 1)):
        row = pixels[y]
        for x in range(max(0, int(cx - radius)), min(width, int(cx + radius) + 1)):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                values.append(row[x])
    return values


def _annulus_values(
    pixels: list[bytearray],
    width: int,
    height: int,
    cx: float,
    cy: float,
    inner_radius: float,
    outer_radius: float,
) -> list[int]:
    values = []
    inner2 = inner_radius * inner_radius
    outer2 = outer_radius * outer_radius
    for y in range(max(0, int(cy - outer_radius)), min(height, int(cy + outer_radius) + 1)):
        row = pixels[y]
        for x in range(max(0, int(cx - outer_radius)), min(width, int(cx + outer_radius) + 1)):
            dist2 = (x - cx) ** 2 + (y - cy) ** 2
            if inner2 <= dist2 <= outer2:
                values.append(row[x])
    return values


def _stddev(values: list[int]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def average_hash(image: dict[str, Any], hash_size: int = 8) -> str:
    pixels: list[bytearray] = image["pixels"]
    width = int(image["width"])
    height = int(image["height"])
    values = []
    for gy in range(hash_size):
        y0 = int(gy * height / hash_size)
        y1 = max(y0 + 1, int((gy + 1) * height / hash_size))
        for gx in range(hash_size):
            x0 = int(gx * width / hash_size)
            x1 = max(x0 + 1, int((gx + 1) * width / hash_size))
            total = 0
            count = 0
            for y in range(y0, min(y1, height)):
                row = pixels[y]
                for x in range(x0, min(x1, width)):
                    total += row[x]
                    count += 1
            values.append(total / max(count, 1))
    mean = sum(values) / len(values)
    bits = 0
    for value in values:
        bits = (bits << 1) | int(value >= mean)
    return f"{bits:016x}"


def _hamming_hex(left: str, right: str) -> int:
    if not left or not right:
        return 64
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _write_raw_contact_sheet(candidate_rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for row in candidate_rows:
        uri = Path(row["image_path"]).resolve().as_uri()
        label = html.escape(
            f"{row['candidate_rank']}. {row['image_id']} score={row['clarity_score']}"
        )
        cards.append(
            f"<figure><img src=\"{uri}\" alt=\"{label}\">"
            f"<figcaption>{label}<br>{html.escape(row['selection_reason'])}</figcaption></figure>"
        )
    path.write_text(_html_page("TEM Image Candidates v2", cards), encoding="utf-8")


def _write_position_overlay_contact_sheet(
    candidate_rows: list[dict[str, str]], path: Path, max_overlay_points: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for row in candidate_rows:
        uri = Path(row["image_path"]).resolve().as_uri()
        points = read_position_points(row)
        width = _safe_int(row.get("width")) or 256
        height = _safe_int(row.get("height")) or 256
        circles = []
        for x, y, radius in _sample_points(points, max_overlay_points):
            circle_radius = max(1.5, min(4.0, (radius or 4.0) * 0.25))
            circles.append(
                f"<circle cx=\"{x:.3f}\" cy=\"{y:.3f}\" r=\"{circle_radius:.3f}\" />"
            )
        label = html.escape(
            f"{row['candidate_rank']}. {row['image_id']} position overlay, "
            f"points={len(points)}, score={row['clarity_score']}"
        )
        cards.append(
            f"<figure><div class=\"overlay\"><img src=\"{uri}\" alt=\"{label}\">"
            f"<svg viewBox=\"0 0 {width} {height}\" preserveAspectRatio=\"none\">"
            + "".join(circles)
            + f"</svg></div><figcaption>{label}</figcaption></figure>"
        )
    path.write_text(_html_page("TEM Position Overlay Candidates v2", cards, overlay=True), encoding="utf-8")


def _html_page(title: str, cards: list[str], overlay: bool = False) -> str:
    overlay_css = ""
    if overlay:
        overlay_css = """
.overlay { position: relative; width: 100%; }
.overlay img { display: block; width: 100%; max-height: 260px; object-fit: contain; background: #111; }
.overlay svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
circle { fill: none; stroke: #ff3b30; stroke-width: 1.8; vector-effect: non-scaling-stroke; }
"""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
body {{ font-family: Georgia, serif; margin: 24px; background: #f3efe5; color: #1d1b16; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 18px; }}
figure {{ margin: 0; padding: 12px; background: #fffaf0; border: 1px solid #d8c29d; }}
img {{ width: 100%; max-height: 260px; object-fit: contain; background: #111; }}
figcaption {{ margin-top: 8px; font-size: 13px; line-height: 1.35; }}
{overlay_css}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p>These are v2 manual-review candidates only. They are not the final training set.</p>
<div class="grid">
{os.linesep.join(cards)}
</div>
</body>
</html>
"""


def _append_ara_updates(
    config: dict[str, Any], manifest_count: int, scored_count: int, candidate_count: int
) -> None:
    ara = config.get("ara", {})
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_path = Path(ara.get("exploration_log_path", "ara/EXPLORATION_LOG.md"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""

## Stage 1 v2 Candidate Re-Screen - {timestamp}

### Reason
The first candidate set contained multiple images where atom columns were not
visually separable, lattice structure was unclear, or noise/blur dominated. Such
images are not suitable as first-round graph reproduction data.

### Command
```powershell
.\\.venv\\Scripts\\python.exe scripts\\stage1_rescreen_candidates.py --config configs\\stage1_tem_imagenet_v2.yaml
```

### Parameters
- seed: {config.get("seed", 42)}
- candidate_count: {config.get("selection", {}).get("candidate_count", 12)}
- min_position_points: {config.get("selection", {}).get("min_position_points", 6)}
- max_quality_scored_images: {config.get("selection", {}).get("max_quality_scored_images", 2400)}

### Results
- manifest_rows: {manifest_count}
- scored_rows: {scored_count}
- candidate_rows: {candidate_count}
- selected_images_candidates_v2.csv generated for manual review only.
- manual_review_template_v2.csv generated with pending review decisions.
- contact_sheet_v2.html generated.
- position_overlay_contact_sheet_v2.html generated.

### Guardrails
No selected_images.csv is generated by this v2 rescreen. Weak labels and
position overlays are review aids, not ground truth.
"""
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(text)

    skill_path = Path(
        ara.get("skills", {}).get(
            "tem_image_selection", "ara/SKILLS/tem-image-selection/SKILL.md"
        )
    )
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    with skill_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            f"""

## Stage 1 v2 Re-Screen
- Reason: v1 candidates included multiple images with unclear atom columns,
  indistinct lattices, dominant noise texture, or blur.
- Procedure: run scripts/stage1_rescreen_candidates.py with
  configs/stage1_tem_imagenet_v2.yaml.
- Scoring: require position/radius or positionRadius companions, enough
  position points, position-local atom contrast/SNR, global contrast, and a
  noise-to-contrast penalty.
- Outputs: selected_images_candidates_v2.csv, manual_review_template_v2.csv,
  contact_sheet_v2.html, and position_overlay_contact_sheet_v2.html.
- Status: {candidate_count} candidates generated for manual review only.
"""
        )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(
    path: Path, rows: list[dict[str, str]], fieldnames: list[str] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _safe_int(value: str | None) -> int:
    try:
        return int(value or 0)
    except ValueError:
        return 0


def _fmt(value: float) -> str:
    return f"{value:.6f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 v2 clear atom candidate rescreen")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    summary = run_rescreen(args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
