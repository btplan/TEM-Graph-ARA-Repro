"""Extract hop-neighborhood graph samples with 9D grayscale node features."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import pickle
import random
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage1_rescreen_candidates import read_png_grayscale
from tem_graph_ara.stage2_position_centers import draw_filled_circle, set_pixel, write_rgb_png
from tem_graph_ara.stage3_corrected_delaunay_graphs import draw_line


META_COLUMNS = [
    "sample_id",
    "image_id",
    "center_node_id",
    "center_x",
    "center_y",
    "hop",
    "n_nodes",
    "n_edges",
    "main_train_candidate",
    "label",
    "label_source",
    "split",
    "status",
]

SUMMARY_COLUMNS = [
    "image_id",
    "n_samples",
    "n_main_train_candidate_samples",
    "mean_sample_nodes",
    "mean_sample_edges",
    "min_sample_nodes",
    "max_sample_nodes",
    "status",
    "train_candidate",
]


def extract_graph_samples(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    rng = random.Random(seed)
    selected_rows = _read_csv(Path(config["inputs"]["selected_images_csv"]))
    graph_stats_rows = _read_csv(Path(config["inputs"]["graph_stats_csv"]))
    image_splits = assign_image_splits(selected_rows, config.get("splits", {}))
    selected_by_id = {row["image_id"]: row for row in selected_rows}

    _ensure_output_dirs(config)
    all_samples: list[dict[str, Any]] = []
    meta_rows: list[dict[str, str]] = []
    summary_rows: list[dict[str, str]] = []
    images_by_id: dict[str, dict[str, Any]] = {}
    node_cache: dict[str, list[dict[str, Any]]] = {}
    edge_cache: dict[str, list[tuple[int, int]]] = {}

    for stats in graph_stats_rows:
        image_id = stats["image_id"]
        status = stats.get("status", "")
        if status.startswith("failed"):
            summary_rows.append(_empty_summary_row(stats))
            continue

        nodes_path = Path(config["inputs"]["graphs_dir"]) / f"{image_id}_nodes.csv"
        edges_path = Path(config["inputs"]["graphs_dir"]) / f"{image_id}_edges.csv"
        nodes = read_nodes(nodes_path)
        edges = read_edges(edges_path)
        node_cache[image_id] = nodes
        edge_cache[image_id] = edges
        if not nodes:
            summary_rows.append(_empty_summary_row(stats))
            continue

        image = _read_image_for_id(image_id, selected_by_id.get(image_id, {}), config)
        images_by_id[image_id] = image
        adjacency = build_adjacency(nodes, edges)
        median_nn = _median_nn_distance(stats, nodes)
        graph_samples = extract_samples_for_graph(
            image_id=image_id,
            nodes=nodes,
            edges=edges,
            adjacency=adjacency,
            image=image,
            graph_stats=stats,
            image_split=image_splits.get(image_id, "train"),
            median_nn_distance=median_nn,
            config=config,
        )
        all_samples.extend(graph_samples)
        meta_rows.extend(meta_row(sample, status) for sample in graph_samples)
        summary_rows.append(summary_row(image_id, graph_samples, stats))

    output_paths = config["outputs"]
    _write_pickle(Path(output_paths["graph_samples_pkl"]), all_samples)
    _write_csv(Path(output_paths["graph_samples_meta_csv"]), meta_rows, META_COLUMNS)
    _write_csv(Path(output_paths["graph_samples_summary_csv"]), summary_rows, SUMMARY_COLUMNS)
    example_samples = choose_example_samples(all_samples, config, rng)
    example_png_status = write_examples_png(
        Path(output_paths["graph_sample_examples_png"]),
        example_samples,
        images_by_id,
        config,
    )
    write_examples_html(
        Path(output_paths["graph_sample_examples_html"]),
        example_samples,
        output_paths["graph_sample_examples_png"],
        example_png_status,
    )
    _write_summary(Path(output_paths["summary_md"]), all_samples, summary_rows, config, example_png_status)
    _append_ara_documents(config, all_samples, summary_rows)

    main_count = sum(1 for sample in all_samples if sample["main_train_candidate"])
    return {
        "total_samples": len(all_samples),
        "main_train_candidate_samples": main_count,
        "graph_samples_pkl": str(Path(output_paths["graph_samples_pkl"])),
        "graph_samples_meta_csv": str(Path(output_paths["graph_samples_meta_csv"])),
        "graph_samples_summary_csv": str(Path(output_paths["graph_samples_summary_csv"])),
        "graph_sample_examples_html": str(Path(output_paths["graph_sample_examples_html"])),
        "graph_sample_examples_png": str(Path(output_paths["graph_sample_examples_png"]))
        if example_png_status == "written"
        else "",
        "summary_md": str(Path(output_paths["summary_md"])),
    }


def extract_samples_for_graph(
    *,
    image_id: str,
    nodes: list[dict[str, Any]],
    edges: list[tuple[int, int]],
    adjacency: dict[int, set[int]],
    image: dict[str, Any],
    graph_stats: dict[str, str],
    image_split: str,
    median_nn_distance: float,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    hop = int(config.get("samples", {}).get("hop", 2))
    min_sample_nodes = int(config.get("samples", {}).get("min_sample_nodes", 3))
    label = str(config.get("labels", {}).get("label", "unknown"))
    label_source = str(config.get("labels", {}).get("label_source", "none"))
    source = str(config.get("samples", {}).get("source", "stage3_corrected_delaunay_graph"))
    main_train_candidate = graph_stats.get("train_candidate", "").lower() == "true"
    node_by_id = {int(node["node_id"]): node for node in nodes}
    samples = []

    for center_node_id in sorted(node_by_id):
        sample_node_ids = nodes_within_hops(adjacency, center_node_id, hop)
        if len(sample_node_ids) < min_sample_nodes:
            continue
        node_id_to_local = {node_id: index for index, node_id in enumerate(sample_node_ids)}
        sample_edges = [
            (node_id_to_local[src], node_id_to_local[dst])
            for src, dst in edges
            if src in node_id_to_local and dst in node_id_to_local
        ]
        center = node_by_id[center_node_id]
        coords = [[float(node_by_id[node_id]["x"]), float(node_by_id[node_id]["y"])] for node_id in sample_node_ids]
        rel_coords = [
            [
                (coord[0] - float(center["x"])) / median_nn_distance,
                (coord[1] - float(center["y"])) / median_nn_distance,
            ]
            for coord in coords
        ]
        features = [
            extract_3x3_feature(image, float(node_by_id[node_id]["x"]), float(node_by_id[node_id]["y"]))
            for node_id in sample_node_ids
        ]
        edge_index = [
            [src for src, _ in sample_edges],
            [dst for _, dst in sample_edges],
        ]
        sample_id = f"{image_id}_n{center_node_id:06d}_h{hop}"
        sample = {
            "sample_id": sample_id,
            "image_id": image_id,
            "center_node_id": center_node_id,
            "hop": hop,
            "node_ids": sample_node_ids,
            "x": [coord[0] for coord in coords],
            "y": [coord[1] for coord in coords],
            "x_rel": [coord[0] for coord in rel_coords],
            "y_rel": [coord[1] for coord in rel_coords],
            "features": features,
            "features_9d": features,
            "coords": coords,
            "rel_coords": rel_coords,
            "edge_index": edge_index,
            "center_node_local_index": node_id_to_local[center_node_id],
            "label": label,
            "label_source": label_source,
            "split": image_split,
            "main_train_candidate": main_train_candidate,
            "source": source,
        }
        samples.append(sample)
    return samples


def nodes_within_hops(adjacency: dict[int, set[int]], center_node_id: int, hop: int) -> list[int]:
    distances = {center_node_id: 0}
    queue: deque[int] = deque([center_node_id])
    while queue:
        node_id = queue.popleft()
        if distances[node_id] >= hop:
            continue
        for neighbor in sorted(adjacency.get(node_id, set())):
            if neighbor in distances:
                continue
            distances[neighbor] = distances[node_id] + 1
            queue.append(neighbor)
    return sorted(distances)


def extract_3x3_feature(image: dict[str, Any], x: float, y: float) -> list[float]:
    pixels: list[bytearray] = image["pixels"]
    width = int(image["width"])
    height = int(image["height"])
    cx = int(round(x))
    cy = int(round(y))
    values = []
    for yy in range(cy - 1, cy + 2):
        for xx in range(cx - 1, cx + 2):
            if 0 <= xx < width and 0 <= yy < height:
                values.append(pixels[yy][xx] / 255.0)
            else:
                values.append(0.0)
    return values


def assign_image_splits(selected_rows: list[dict[str, str]], split_config: dict[str, Any]) -> dict[str, str]:
    valid_values = set(split_config.get("valid_values", ["train", "val", "test"]))
    assigned: dict[str, str] = {}
    invalid_ids = []
    for row in selected_rows:
        image_id = row["image_id"]
        split = row.get("split", "").strip()
        if split in valid_values:
            assigned[image_id] = split
        else:
            invalid_ids.append(image_id)
    if invalid_ids:
        stable = stable_split_by_image_id(
            [row["image_id"] for row in selected_rows],
            float(split_config.get("train_ratio", 0.70)),
            float(split_config.get("val_ratio", 0.15)),
        )
        for image_id in invalid_ids:
            assigned[image_id] = stable[image_id]
    return assigned


def stable_split_by_image_id(image_ids: list[str], train_ratio: float, val_ratio: float) -> dict[str, str]:
    ordered = sorted(dict.fromkeys(image_ids))
    n = len(ordered)
    if n == 0:
        return {}
    if n == 1:
        return {ordered[0]: "train"}
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(0, int(round(n * val_ratio)))
    if n >= 3:
        n_val = max(1, n_val)
    if n_train + n_val >= n:
        n_train = max(1, n - 2) if n >= 3 else 1
        n_val = 1 if n >= 3 else 0
    splits: dict[str, str] = {}
    for index, image_id in enumerate(ordered):
        if index < n_train:
            splits[image_id] = "train"
        elif index < n_train + n_val:
            splits[image_id] = "val"
        else:
            splits[image_id] = "test"
    return splits


def build_adjacency(nodes: list[dict[str, Any]], edges: list[tuple[int, int]]) -> dict[int, set[int]]:
    node_ids = {int(node["node_id"]) for node in nodes}
    adjacency = {node_id: set() for node_id in node_ids}
    for src, dst in edges:
        if src in node_ids and dst in node_ids:
            adjacency[src].add(dst)
            adjacency[dst].add(src)
    return adjacency


def read_nodes(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for row in _read_csv(path):
        try:
            rows.append(
                {
                    "image_id": row["image_id"],
                    "node_id": int(row["node_id"]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "radius": float(row["radius"]) if row.get("radius") else math.nan,
                    "degree": int(row.get("degree", "0") or 0),
                    "source": row.get("source", ""),
                    "transform_name": row.get("transform_name", ""),
                }
            )
        except (KeyError, ValueError):
            continue
    return rows


def read_edges(path: Path) -> list[tuple[int, int]]:
    edges = []
    if not path.exists():
        return edges
    for row in _read_csv(path):
        try:
            src, dst = int(row["src"]), int(row["dst"])
            edges.append((src, dst) if src <= dst else (dst, src))
        except (KeyError, ValueError):
            continue
    return sorted(set(edges))


def choose_example_samples(
    samples: list[dict[str, Any]], config: dict[str, Any], rng: random.Random
) -> list[dict[str, Any]]:
    example_count = int(config.get("samples", {}).get("example_count", 12))
    qa_count = int(config.get("samples", {}).get("qa_example_count", 3))
    main_samples = [sample for sample in samples if sample["main_train_candidate"]]
    qa_samples = [sample for sample in samples if not sample["main_train_candidate"]]
    rng.shuffle(main_samples)
    rng.shuffle(qa_samples)
    selected = qa_samples[: min(qa_count, len(qa_samples))]
    selected.extend(main_samples[: max(0, example_count - len(selected))])
    if len(selected) < example_count:
        used = {sample["sample_id"] for sample in selected}
        remaining = [sample for sample in samples if sample["sample_id"] not in used]
        rng.shuffle(remaining)
        selected.extend(remaining[: example_count - len(selected)])
    return selected[:example_count]


def write_examples_png(
    path: Path,
    samples: list[dict[str, Any]],
    images_by_id: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> str:
    if not samples:
        return "no_examples"
    crop_radius = int(config.get("samples", {}).get("example_crop_radius", 28))
    scale = int(config.get("samples", {}).get("example_scale", 4))
    tiles = []
    for sample in samples:
        image = images_by_id.get(sample["image_id"])
        if not image:
            continue
        tiles.append(render_sample_tile(image, sample, crop_radius, scale))
    if not tiles:
        return "no_renderable_examples"
    cols = min(4, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    tile_width = max(len(tile[0]) for tile in tiles)
    tile_height = max(len(tile) for tile in tiles)
    sheet = [[[245, 245, 245] for _ in range(cols * tile_width)] for _ in range(rows * tile_height)]
    for index, tile in enumerate(tiles):
        col = index % cols
        row = index // cols
        paste_tile(sheet, tile, col * tile_width, row * tile_height)
    write_rgb_png(path, sheet, len(sheet[0]), len(sheet))
    return "written"


def render_sample_tile(
    image: dict[str, Any], sample: dict[str, Any], crop_radius: int, scale: int
) -> list[list[list[int]]]:
    pixels: list[bytearray] = image["pixels"]
    width = int(image["width"])
    height = int(image["height"])
    center_x = sample["x"][sample["center_node_local_index"]]
    center_y = sample["y"][sample["center_node_local_index"]]
    left = max(0, int(round(center_x)) - crop_radius)
    top = max(0, int(round(center_y)) - crop_radius)
    right = min(width - 1, int(round(center_x)) + crop_radius)
    bottom = min(height - 1, int(round(center_y)) + crop_radius)
    crop_width = max(1, right - left + 1)
    crop_height = max(1, bottom - top + 1)
    title_height = 10
    tile = [[[255, 255, 255] for _ in range(crop_width * scale)] for _ in range(crop_height * scale + title_height)]
    for yy in range(crop_height):
        for xx in range(crop_width):
            value = pixels[top + yy][left + xx]
            for sy in range(scale):
                for sx in range(scale):
                    tile[title_height + yy * scale + sy][xx * scale + sx] = [value, value, value]

    for src, dst in zip(sample["edge_index"][0], sample["edge_index"][1]):
        x0 = int(round((sample["x"][src] - left) * scale))
        y0 = title_height + int(round((sample["y"][src] - top) * scale))
        x1 = int(round((sample["x"][dst] - left) * scale))
        y1 = title_height + int(round((sample["y"][dst] - top) * scale))
        draw_line(tile, x0, y0, x1, y1, [0, 96, 255])

    for index, (x, y) in enumerate(zip(sample["x"], sample["y"])):
        color = [255, 220, 0] if index == sample["center_node_local_index"] else [255, 0, 0]
        radius = 2.2 if index == sample["center_node_local_index"] else 1.6
        draw_filled_circle(
            tile,
            (x - left) * scale,
            title_height + (y - top) * scale,
            radius,
            color,
        )
    return tile


def paste_tile(sheet: list[list[list[int]]], tile: list[list[list[int]]], x0: int, y0: int) -> None:
    for y, row in enumerate(tile):
        for x, value in enumerate(row):
            sheet[y0 + y][x0 + x] = value[:]


def write_examples_html(
    path: Path,
    samples: list[dict[str, Any]],
    examples_png: str,
    png_status: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample in samples:
        rows.append(
            "<tr>"
            f"<td>{html.escape(sample['sample_id'])}</td>"
            f"<td>{html.escape(sample['image_id'])}</td>"
            f"<td>{sample['hop']}</td>"
            f"<td>{len(sample['node_ids'])}</td>"
            f"<td>{len(sample['edge_index'][0])}</td>"
            f"<td>{str(sample['main_train_candidate']).lower()}</td>"
            "</tr>"
        )
    image_html = ""
    if png_status == "written":
        image_html = f"<img src=\"{Path(examples_png).name}\" alt=\"graph sample examples\">"
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Stage 4 Graph Sample Examples</title>
<style>
body {{ font-family: Georgia, serif; margin: 24px; background: #f4efe5; color: #17140f; }}
img {{ max-width: 100%; border: 1px solid #b8aa91; background: #fff; }}
table {{ border-collapse: collapse; margin-top: 18px; width: 100%; font-size: 13px; }}
th, td {{ border: 1px solid #c9bda8; padding: 6px 8px; text-align: left; }}
th {{ background: #efe3cf; }}
</style>
</head>
<body>
<h1>Stage 4 Graph Sample Examples</h1>
<p>Local graph sample crops. Yellow marks the center node, red marks sample nodes, blue marks internal sample edges.</p>
<p>PNG status: {html.escape(png_status)}</p>
{image_html}
<table>
<thead><tr><th>sample_id</th><th>image_id</th><th>hop</th><th>n_nodes</th><th>n_edges</th><th>main_train_candidate</th></tr></thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</body>
</html>
""",
        encoding="utf-8",
        newline="\n",
    )


def meta_row(sample: dict[str, Any], status: str) -> dict[str, str]:
    center_index = int(sample["center_node_local_index"])
    return {
        "sample_id": sample["sample_id"],
        "image_id": sample["image_id"],
        "center_node_id": str(sample["center_node_id"]),
        "center_x": f"{sample['x'][center_index]:.6f}",
        "center_y": f"{sample['y'][center_index]:.6f}",
        "hop": str(sample["hop"]),
        "n_nodes": str(len(sample["node_ids"])),
        "n_edges": str(len(sample["edge_index"][0])),
        "main_train_candidate": _bool_text(bool(sample["main_train_candidate"])),
        "label": sample["label"],
        "label_source": sample["label_source"],
        "split": sample["split"],
        "status": status,
    }


def summary_row(
    image_id: str, samples: list[dict[str, Any]], graph_stats: dict[str, str]
) -> dict[str, str]:
    node_counts = [len(sample["node_ids"]) for sample in samples]
    edge_counts = [len(sample["edge_index"][0]) for sample in samples]
    main_count = sum(1 for sample in samples if sample["main_train_candidate"])
    return {
        "image_id": image_id,
        "n_samples": str(len(samples)),
        "n_main_train_candidate_samples": str(main_count),
        "mean_sample_nodes": _fmt_mean(node_counts),
        "mean_sample_edges": _fmt_mean(edge_counts),
        "min_sample_nodes": str(min(node_counts)) if node_counts else "0",
        "max_sample_nodes": str(max(node_counts)) if node_counts else "0",
        "status": graph_stats.get("status", ""),
        "train_candidate": graph_stats.get("train_candidate", ""),
    }


def _empty_summary_row(graph_stats: dict[str, str]) -> dict[str, str]:
    return {
        "image_id": graph_stats.get("image_id", ""),
        "n_samples": "0",
        "n_main_train_candidate_samples": "0",
        "mean_sample_nodes": "0.000000",
        "mean_sample_edges": "0.000000",
        "min_sample_nodes": "0",
        "max_sample_nodes": "0",
        "status": graph_stats.get("status", ""),
        "train_candidate": graph_stats.get("train_candidate", ""),
    }


def _write_summary(
    path: Path,
    samples: list[dict[str, Any]],
    summary_rows: list[dict[str, str]],
    config: dict[str, Any],
    example_png_status: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    main_count = sum(1 for sample in samples if sample["main_train_candidate"])
    node_counts = [len(sample["node_ids"]) for sample in samples]
    edge_counts = [len(sample["edge_index"][0]) for sample in samples]
    hop = int(config.get("samples", {}).get("hop", 2))
    text = f"""# Stage 4 Graph Sample Extraction Summary

## Scope
This stage reproduces graph sample extraction from corrected Delaunay atom
graphs in outputs/stage3_corrected only.

## Method
- Each graph sample is centered on one atom graph node.
- The configured hop radius is hop={hop}.
- Node features are 3x3 grayscale image patches flattened into 9D vectors and
  normalized to 0-1.
- Sample coordinates are normalized relative to the center node by
  median_nn_distance.
- Current label policy is label=unknown and label_source=none.

## Label Boundary
- There are no normal / defect / vacancy labels in this stage.
- main_train_candidate indicates graph/image suitability for first-round
  training, not a class label.
- QA-only graphs are retained for visualization, failure cases, and later
  extension, but are not the default first main training set.
- graph_samples.pkl is the input for later synthetic labels, weak labels, and
  EGNN experiments.

## Results
- total_samples: {len(samples)}
- main_train_candidate_samples: {main_count}
- mean_hop{hop}_sample_nodes: {_fmt_mean(node_counts)}
- mean_hop{hop}_sample_edges: {_fmt_mean(edge_counts)}
- graph_samples_pkl: {config["outputs"]["graph_samples_pkl"]}
- graph_samples_meta_csv: {config["outputs"]["graph_samples_meta_csv"]}
- graph_samples_summary_csv: {config["outputs"]["graph_samples_summary_csv"]}
- graph_sample_examples_html: {config["outputs"]["graph_sample_examples_html"]}
- graph_sample_examples_png_status: {example_png_status}

## Per-Image Summary
| image_id | n_samples | main_samples | mean_nodes | mean_edges | status | train_candidate |
| --- | ---: | ---: | ---: | ---: | --- | --- |
"""
    for row in summary_rows:
        text += (
            f"| {row['image_id']} | {row['n_samples']} | "
            f"{row['n_main_train_candidate_samples']} | {row['mean_sample_nodes']} | "
            f"{row['mean_sample_edges']} | {row['status']} | {row['train_candidate']} |\n"
        )
    text += """
## Guardrails
This stage did not generate weak labels, EGNN code, ResNet code, metrics, model
checkpoints, or training outputs.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def _append_ara_documents(
    config: dict[str, Any],
    samples: list[dict[str, Any]],
    summary_rows: list[dict[str, str]],
) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    main_count = sum(1 for sample in samples if sample["main_train_candidate"])
    per_image = ", ".join(f"{row['image_id']}:{row['n_samples']}" for row in summary_rows)
    hop = int(config.get("samples", {}).get("hop", 2))
    section = f"""

## Stage 4 Graph Sample Extraction - {timestamp}

### Goal
Extract hop={hop} graph samples from outputs/stage3_corrected corrected Delaunay
graphs, including 9D node grayscale features and relative coordinates.

### Results
- total_samples: {len(samples)}
- main_train_candidate_samples: {main_count}
- graph_samples_pkl: {config["outputs"]["graph_samples_pkl"]}
- graph_samples_meta_csv: {config["outputs"]["graph_samples_meta_csv"]}
- graph_samples_summary_csv: {config["outputs"]["graph_samples_summary_csv"]}
- examples_html: {config["outputs"]["graph_sample_examples_html"]}
- per_image_samples: {per_image}

### Label Boundary
Current graph sample labels are label=unknown and label_source=none. No normal /
defect / vacancy labels are created in this stage, and main_train_candidate is
not a class label.

### Guardrails
Only outputs/stage3_corrected is used. Old outputs/stage3 remains invalid. This
stage did not create weak labels, EGNN/ResNet code, metrics, checkpoints, or
training outputs.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["delaunay_graph_construction"]),
        "# delaunay-graph-construction\n",
        f"""

## Stage 4 Graph Sample Extraction
- Config: configs/stage4_graph_samples.yaml.
- Script: scripts/stage4_extract_graph_samples.py.
- Inputs: outputs/stage3_corrected/graph_stats.csv and
  outputs/stage3_corrected/graphs.
- Old outputs/stage3 is not used.
- Samples are centered on atom graph nodes and use hop={hop} neighborhoods by
  default.
- main_train_candidate is inherited from graph_stats.csv and is a data-quality
  flag, not a label.
""",
    )
    _append_text(
        Path(ara["skills"]["egnn_defect_classification"]),
        "# egnn-defect-classification\n",
        f"""

## Stage 4 Graph Samples Available
- graph_samples.pkl is now available at {config["outputs"]["graph_samples_pkl"]}.
- Each sample includes 9D node features, absolute coordinates, relative
  coordinates, edge_index, center node index, split, and main_train_candidate.
- Labels remain label=unknown and label_source=none.
- EGNN, ResNet, weak-label construction, metrics, and training are still pending
  and must not treat these unknown labels as ground truth.
""",
    )
    _update_task_graph(Path(ara["task_graph_path"]))


def _update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            """version: 1
project: TEM-Graph-ARA-Repro
status: stage4_graph_samples_complete
nodes:
  - id: stage4_feature_and_weak_label_generation
    title: Graph sample extraction with 9D features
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
            lines[index] = "status: stage4_graph_samples_complete"
            break
    text = "\n".join(lines) + "\n"
    text = text.replace(
        "  - id: stage4_feature_and_weak_label_generation\n"
        "    title: 9D node features, coordinates, and weak labels\n"
        "    status: pending",
        "  - id: stage4_feature_and_weak_label_generation\n"
        "    title: Graph sample extraction with 9D features\n"
        "    status: completed\n"
        "    outputs:\n"
        "      - outputs/stage4/graph_samples/graph_samples.pkl\n"
        "      - outputs/stage4/graph_samples/graph_samples_meta.csv\n"
        "      - outputs/stage4/graph_samples_summary.csv\n"
        "      - outputs/stage4/graph_sample_examples.html\n"
        "      - outputs/stage4/stage4_summary.md",
        1,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def _median_nn_distance(stats: dict[str, str], nodes: list[dict[str, Any]]) -> float:
    try:
        value = float(stats.get("median_nn_distance", ""))
        if value > 0:
            return value
    except ValueError:
        pass
    distances = []
    for index, node in enumerate(nodes):
        nearest = math.inf
        for other_index, other in enumerate(nodes):
            if index == other_index:
                continue
            nearest = min(nearest, math.hypot(float(node["x"]) - float(other["x"]), float(node["y"]) - float(other["y"])))
        if not math.isinf(nearest):
            distances.append(nearest)
    if not distances:
        return 1.0
    distances.sort()
    mid = len(distances) // 2
    if len(distances) % 2:
        return max(distances[mid], 1e-6)
    return max((distances[mid - 1] + distances[mid]) / 2.0, 1e-6)


def _read_image_for_id(image_id: str, selected: dict[str, str], config: dict[str, Any]) -> dict[str, Any]:
    csv_path = Path(selected.get("image_path", ""))
    image_path = csv_path if csv_path.exists() else Path(config["inputs"]["images_dir"]) / f"{image_id}.png"
    return read_png_grayscale(image_path)


def _ensure_output_dirs(config: dict[str, Any]) -> None:
    for key in (
        "graph_samples_dir",
    ):
        Path(config["outputs"][key]).mkdir(parents=True, exist_ok=True)
    for key, value in config["outputs"].items():
        if key.endswith("_csv") or key.endswith("_pkl") or key.endswith("_html") or key.endswith("_png") or key.endswith("_md"):
            Path(value).parent.mkdir(parents=True, exist_ok=True)


def _write_pickle(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(data, handle)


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


def _fmt_mean(values: list[int]) -> str:
    return f"{(sum(values) / len(values)):.6f}" if values else "0.000000"


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract Stage 4 graph samples")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    result = extract_graph_samples(args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
