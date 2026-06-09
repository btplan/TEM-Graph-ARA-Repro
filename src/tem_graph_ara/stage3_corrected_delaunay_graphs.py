"""Build corrected Delaunay graphs from Stage 2c swapped_yx centers."""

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
    draw_filled_circle,
    draw_text,
    set_pixel,
    write_rgb_png,
)


NODE_COLUMNS = ["image_id", "node_id", "x", "y", "radius", "degree", "source", "transform_name"]
EDGE_COLUMNS = ["image_id", "edge_id", "src", "dst", "x_src", "y_src", "x_dst", "y_dst", "length"]
GRAPH_STATS_COLUMNS = [
    "image_id",
    "n_centers_raw",
    "n_nodes",
    "n_removed_out_of_bounds",
    "n_edges_raw",
    "n_edges",
    "median_nn_distance",
    "edge_threshold",
    "mean_degree",
    "status",
    "train_candidate",
    "notes",
]


def build_corrected_delaunay_graphs(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    selected_rows = _read_csv(Path(config["inputs"]["selected_images_csv"]))
    graphs_dir = Path(config["outputs"]["graphs_dir"])
    overlays_dir = Path(config["outputs"]["overlays_dir"])
    graphs_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    stats_rows: list[dict[str, str]] = []
    nodes_files: list[str] = []
    edges_files: list[str] = []
    overlay_files: list[str] = []

    for selected in selected_rows:
        result = process_corrected_image_graph(selected, config, graphs_dir, overlays_dir)
        stats_rows.append(result["stats"])
        nodes_files.append(result["nodes_csv"])
        edges_files.append(result["edges_csv"])
        if result.get("overlay_png"):
            overlay_files.append(result["overlay_png"])

    graph_stats_csv = Path(config["outputs"]["graph_stats_csv"])
    summary_md = Path(config["outputs"]["summary_md"])
    _write_csv(graph_stats_csv, stats_rows, GRAPH_STATS_COLUMNS)
    _write_summary(summary_md, stats_rows, nodes_files, edges_files, overlay_files, config)
    _append_ara_documents(config, stats_rows)

    successful = sum(row["status"] in {"pass", "small_graph", "very_small_graph"} for row in stats_rows)
    train_candidates = sum(row["train_candidate"] == "true" for row in stats_rows)
    return {
        "processed_images": len(selected_rows),
        "successful_graphs": successful,
        "train_candidate_graphs": train_candidates,
        "graph_stats_csv": str(graph_stats_csv),
        "summary_md": str(summary_md),
        "nodes_files": nodes_files,
        "edges_files": edges_files,
        "overlay_files": overlay_files,
    }


def process_corrected_image_graph(
    selected: dict[str, str],
    config: dict[str, Any],
    graphs_dir: Path,
    overlays_dir: Path,
) -> dict[str, str | dict[str, str]]:
    image_id = selected["image_id"]
    centers_path = Path(config["inputs"]["corrected_centers_dir"]) / f"{image_id}_centers.csv"
    image_path = resolve_existing_image(selected, config)
    centers_raw = read_corrected_centers(centers_path)
    width, height = image_dimensions(image_path, selected)
    valid_centers, removed_count = filter_oob_centers(centers_raw, width, height)

    nodes_csv = graphs_dir / f"{image_id}_nodes.csv"
    edges_csv = graphs_dir / f"{image_id}_edges.csv"
    overlay_png = overlays_dir / f"{image_id}_graph_overlay.png"
    edge_ratio = float(config.get("graph", {}).get("edge_ratio", 1.45))

    notes: list[str] = ["input_stage2c_corrected_centers"]
    edges_raw: set[tuple[int, int]] = set()
    edges_filtered: list[dict[str, float | int]] = []
    median_nn = math.nan
    edge_threshold = math.nan

    if not centers_path.exists():
        status = "failed_too_few_points"
        notes.append("corrected_centers_missing")
    elif len(valid_centers) < 3:
        status = "failed_too_few_points"
        notes.append("fewer_than_3_valid_in_bounds_centers")
    else:
        try:
            edges_raw = delaunay_edges(valid_centers)
            median_nn = median_nearest_neighbor_distance(valid_centers)
            edge_threshold = median_nn * edge_ratio
            edges_filtered = filter_edges_by_length(valid_centers, edges_raw, edge_threshold)
            status = graph_status(len(valid_centers))
        except Exception as exc:
            status = "failed_delaunay_error"
            notes.append(f"delaunay_error:{exc.__class__.__name__}")

    degree_by_node = compute_degrees(len(valid_centers), edges_filtered)
    node_rows = node_rows_from_centers(image_id, valid_centers, degree_by_node)
    edge_rows = edge_rows_from_edges(image_id, valid_centers, edges_filtered)
    _write_csv(nodes_csv, node_rows, NODE_COLUMNS)
    _write_csv(edges_csv, edge_rows, EDGE_COLUMNS)
    if image_path.exists():
        write_graph_overlay_png(overlay_png, image_path, image_id, valid_centers, edges_filtered, status)

    mean_degree = sum(degree_by_node.values()) / len(valid_centers) if valid_centers else 0.0
    train_candidate = status == "pass" and len(valid_centers) >= 40
    if removed_count:
        notes.append(f"removed_out_of_bounds:{removed_count}")
    if status in {"small_graph", "very_small_graph"}:
        notes.append("retained_for_QA_not_primary_training")
    stats = {
        "image_id": image_id,
        "n_centers_raw": str(len(centers_raw)),
        "n_nodes": str(len(valid_centers)),
        "n_removed_out_of_bounds": str(removed_count),
        "n_edges_raw": str(len(edges_raw)),
        "n_edges": str(len(edges_filtered)),
        "median_nn_distance": "" if math.isnan(median_nn) else f"{median_nn:.6f}",
        "edge_threshold": "" if math.isnan(edge_threshold) else f"{edge_threshold:.6f}",
        "mean_degree": f"{mean_degree:.6f}",
        "status": status,
        "train_candidate": "true" if train_candidate else "false",
        "notes": ";".join(notes),
    }
    return {
        "stats": stats,
        "nodes_csv": str(nodes_csv),
        "edges_csv": str(edges_csv),
        "overlay_png": str(overlay_png) if image_path.exists() else "",
    }


def read_corrected_centers(path: Path) -> list[dict[str, float | str]]:
    if not path.exists():
        return []
    rows: list[dict[str, float | str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                rows.append(
                    {
                        "x": float(row["x"]),
                        "y": float(row["y"]),
                        "radius": float(row["radius"]) if row.get("radius") else math.nan,
                        "source": row.get("source", ""),
                        "transform_name": row.get("transform_name", ""),
                    }
                )
            except (KeyError, ValueError):
                continue
    return rows


def filter_oob_centers(
    centers: list[dict[str, float | str]], width: int, height: int
) -> tuple[list[dict[str, float | str]], int]:
    valid = [
        center
        for center in centers
        if 0 <= float(center["x"]) < width and 0 <= float(center["y"]) < height
    ]
    return valid, len(centers) - len(valid)


def delaunay_edges(centers: list[dict[str, float | str]]) -> set[tuple[int, int]]:
    from scipy.spatial import Delaunay

    points = [(float(center["x"]), float(center["y"])) for center in centers]
    tri = Delaunay(points, qhull_options="QJ")
    edges: set[tuple[int, int]] = set()
    for simplex in tri.simplices:
        indices = [int(index) for index in simplex]
        for left, right in (
            (indices[0], indices[1]),
            (indices[1], indices[2]),
            (indices[2], indices[0]),
        ):
            a, b = sorted((left, right))
            edges.add((a, b))
    return edges


def median_nearest_neighbor_distance(centers: list[dict[str, float | str]]) -> float:
    distances = []
    for index, center in enumerate(centers):
        nearest = math.inf
        for other_index, other in enumerate(centers):
            if index == other_index:
                continue
            nearest = min(nearest, euclidean(center, other))
        if not math.isinf(nearest):
            distances.append(nearest)
    if not distances:
        return math.nan
    distances.sort()
    mid = len(distances) // 2
    if len(distances) % 2:
        return distances[mid]
    return (distances[mid - 1] + distances[mid]) / 2.0


def filter_edges_by_length(
    centers: list[dict[str, float | str]],
    edges: set[tuple[int, int]],
    edge_threshold: float,
) -> list[dict[str, float | int]]:
    rows = []
    for src, dst in sorted(edges):
        length = euclidean(centers[src], centers[dst])
        if length <= edge_threshold:
            rows.append({"src": src + 1, "dst": dst + 1, "length": length})
    return rows


def euclidean(left: dict[str, float | str], right: dict[str, float | str]) -> float:
    return math.hypot(float(left["x"]) - float(right["x"]), float(left["y"]) - float(right["y"]))


def compute_degrees(n_nodes: int, edges: list[dict[str, float | int]]) -> dict[int, int]:
    degrees = {index + 1: 0 for index in range(n_nodes)}
    for edge in edges:
        degrees[int(edge["src"])] += 1
        degrees[int(edge["dst"])] += 1
    return degrees


def node_rows_from_centers(
    image_id: str,
    centers: list[dict[str, float | str]],
    degrees: dict[int, int],
) -> list[dict[str, str]]:
    rows = []
    for node_id, center in enumerate(centers, start=1):
        radius = float(center.get("radius", math.nan))
        rows.append(
            {
                "image_id": image_id,
                "node_id": str(node_id),
                "x": f"{float(center['x']):.6f}",
                "y": f"{float(center['y']):.6f}",
                "radius": "" if math.isnan(radius) else f"{radius:.6f}",
                "degree": str(degrees.get(node_id, 0)),
                "source": str(center.get("source", "")),
                "transform_name": str(center.get("transform_name", "")),
            }
        )
    return rows


def edge_rows_from_edges(
    image_id: str,
    centers: list[dict[str, float | str]],
    edges: list[dict[str, float | int]],
) -> list[dict[str, str]]:
    rows = []
    for edge_id, edge in enumerate(edges, start=1):
        src = int(edge["src"])
        dst = int(edge["dst"])
        src_center = centers[src - 1]
        dst_center = centers[dst - 1]
        rows.append(
            {
                "image_id": image_id,
                "edge_id": str(edge_id),
                "src": str(src),
                "dst": str(dst),
                "x_src": f"{float(src_center['x']):.6f}",
                "y_src": f"{float(src_center['y']):.6f}",
                "x_dst": f"{float(dst_center['x']):.6f}",
                "y_dst": f"{float(dst_center['y']):.6f}",
                "length": f"{float(edge['length']):.6f}",
            }
        )
    return rows


def graph_status(n_nodes: int) -> str:
    if n_nodes >= 40:
        return "pass"
    if n_nodes >= 10:
        return "small_graph"
    if n_nodes >= 3:
        return "very_small_graph"
    return "failed_too_few_points"


def write_graph_overlay_png(
    path: Path,
    image_path: Path,
    image_id: str,
    centers: list[dict[str, float | str]],
    edges: list[dict[str, float | int]],
    status: str,
) -> None:
    image = read_png_grayscale(image_path)
    width = int(image["width"])
    height = int(image["height"])
    pixels = [[[value, value, value] for value in row] for row in image["pixels"]]
    for edge in edges:
        src_center = centers[int(edge["src"]) - 1]
        dst_center = centers[int(edge["dst"]) - 1]
        draw_line(
            pixels,
            round(float(src_center["x"])),
            round(float(src_center["y"])),
            round(float(dst_center["x"])),
            round(float(dst_center["y"])),
            [0, 96, 255],
        )
    for center in centers:
        draw_filled_circle(pixels, float(center["x"]), float(center["y"]), 2.0, [255, 0, 0])
    draw_title_band(pixels, f"ID {image_id} N {len(centers)} E {len(edges)} {status}")
    write_rgb_png(path, pixels, width, height)


def draw_line(
    pixels: list[list[list[int]]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: list[int],
) -> None:
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        set_pixel(pixels, x, y, color)
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def draw_title_band(pixels: list[list[list[int]]], text: str) -> None:
    width = len(pixels[0])
    band_height = min(12, len(pixels))
    for y in range(band_height):
        for x in range(width):
            value = int(pixels[y][x][0] * 0.30)
            pixels[y][x] = [value, value, value]
    draw_text(pixels, 2, 2, text.upper(), [255, 255, 0])


def _write_summary(
    path: Path,
    stats_rows: list[dict[str, str]],
    nodes_files: list[str],
    edges_files: list[str],
    overlay_files: list[str],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pass_count = sum(row["status"] == "pass" for row in stats_rows)
    train_count = sum(row["train_candidate"] == "true" for row in stats_rows)
    text = f"""# Stage 3 Corrected Delaunay Graph Summary

## Scope
This stage builds Delaunay atom graphs from Stage 2c corrected centers.

## Input Correction
- This stage uses Stage 2c corrected centers only.
- Old Stage 3 outputs were based on incorrect raw_xy coordinates and are invalid.
- The current corrected Delaunay graphs are the valid inputs for later graph
  sample extraction.
- This stage only generates atom graphs. It does not generate normal / defect /
  vacancy classification labels.

## Parameters
- edge_ratio: {config.get("graph", {}).get("edge_ratio", 1.45)}

## Results
- processed_images: {len(stats_rows)}
- pass_graphs: {pass_count}
- train_candidate_graphs: {train_count}
- graph_stats_csv: {config["outputs"]["graph_stats_csv"]}
- graphs_dir: {config["outputs"]["graphs_dir"]}
- overlays_dir: {config["outputs"]["overlays_dir"]}

## Per-Image Stats
| image_id | n_nodes | n_edges | status | train_candidate | notes |
| --- | ---: | ---: | --- | --- | --- |
"""
    for row in stats_rows:
        text += (
            f"| {row['image_id']} | {row['n_nodes']} | {row['n_edges']} | "
            f"{row['status']} | {row['train_candidate']} | {row['notes']} |\n"
        )
    text += "\n## Generated Files\n"
    for item in nodes_files:
        text += f"- nodes: {item}\n"
    for item in edges_files:
        text += f"- edges: {item}\n"
    for item in overlay_files:
        text += f"- overlay: {item}\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _append_ara_documents(config: dict[str, Any], stats_rows: list[dict[str, str]]) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    train_ids = [row["image_id"] for row in stats_rows if row["train_candidate"] == "true"]
    stats_text = ", ".join(
        f"{row['image_id']}:{row['n_nodes']}n/{row['n_edges']}e/{row['status']}"
        for row in stats_rows
    )
    section = f"""

## Stage 3 Corrected Delaunay Graphs - {timestamp}

### Goal
Rebuild Delaunay planar atom graphs from Stage 2c corrected centers, replacing
the invalid raw_xy Stage 3 outputs.

### Parameters
- edge_ratio: {config.get("graph", {}).get("edge_ratio", 1.45)}

### Results
- processed_images: {len(stats_rows)}
- train_candidate_images: {", ".join(train_ids)}
- graph_stats_csv: {config["outputs"]["graph_stats_csv"]}
- graphs_dir: {config["outputs"]["graphs_dir"]}
- overlays_dir: {config["outputs"]["overlays_dir"]}
- per_image: {stats_text}

### Guardrails
Old outputs/stage3 graphs are invalid because they used raw_xy centers. The
valid downstream graph sample input is outputs/stage3_corrected. This stage did
not create graph classification labels, graph samples, EGNN code, ResNet code,
or training outputs.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["delaunay_graph_construction"]),
        "# delaunay-graph-construction\n",
        f"""

## Stage 3 Corrected Delaunay Graphs
- Input: Stage 2c corrected centers in {config["inputs"]["corrected_centers_dir"]}.
- Old raw_xy Stage 3 outputs are invalid.
- In-bounds corrected centers become graph nodes; out-of-bounds centers are
  filtered only for graph construction.
- SciPy Delaunay generates raw candidate edges.
- Edges longer than median_nn_distance * edge_ratio are removed.
- graph_stats.csv records status and train_candidate.
- This stage creates atom graphs only, not graph labels or samples.
""",
    )
    _update_task_graph(Path(ara["task_graph_path"]))


def _update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "version: 1\nproject: TEM-Graph-ARA-Repro\nstatus: stage3_corrected_delaunay_complete\n",
            encoding="utf-8",
            newline="\n",
        )
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("status: "):
            lines[index] = "status: stage3_corrected_delaunay_complete"
            break
    text = "\n".join(lines) + "\n"
    text = text.replace(
        "  - id: stage3_delaunay_graph_construction\n    title: Delaunay graph construction\n    status: invalidated_needs_rerun_with_stage2c",
        "  - id: stage3_delaunay_graph_construction\n    title: Corrected Delaunay graph construction\n    status: completed",
        1,
    )
    if "outputs/stage3_corrected/graph_stats.csv" not in text:
        text = text.replace(
            "      - outputs/stage3/graph_stats.csv\n      - outputs/stage3/stage3_summary.md\n      - outputs/stage3/graphs\n      - outputs/stage3/graph_overlays",
            "      - outputs/stage3_corrected/graph_stats.csv\n      - outputs/stage3_corrected/stage3_corrected_summary.md\n      - outputs/stage3_corrected/graphs\n      - outputs/stage3_corrected/graph_overlays\n    invalidates:\n      - outputs/stage3/graph_stats.csv\n      - outputs/stage3/stage3_summary.md\n      - outputs/stage3/graphs\n      - outputs/stage3/graph_overlays",
            1,
        )
    path.write_text(text, encoding="utf-8", newline="\n")


def resolve_existing_image(selected: dict[str, str], config: dict[str, Any]) -> Path:
    csv_path = Path(selected.get("image_path", ""))
    if csv_path.exists():
        return csv_path
    return Path(config["inputs"]["images_dir"]) / f"{selected['image_id']}.png"


def image_dimensions(image_path: Path, selected: dict[str, str]) -> tuple[int, int]:
    try:
        image = read_png_grayscale(image_path)
        return int(image["width"]), int(image["height"])
    except Exception:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build corrected Stage 3 Delaunay atom graphs")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    summary = build_corrected_delaunay_graphs(args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
