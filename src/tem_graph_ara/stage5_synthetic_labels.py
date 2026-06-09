"""Build synthetic graph classification labels from Stage 4 graph samples."""

from __future__ import annotations

import argparse
import csv
import copy
import html
import json
import math
import pickle
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage1_rescreen_candidates import read_png_grayscale
from tem_graph_ara.stage2_position_centers import draw_filled_circle, write_rgb_png
from tem_graph_ara.stage3_corrected_delaunay_graphs import draw_line


LABEL_COLUMNS = [
    "synthetic_sample_id",
    "synthetic_parent_sample_id",
    "image_id",
    "split",
    "label",
    "label_source",
    "synthetic_operation",
    "n_nodes",
    "n_edges",
    "synthetic_nodes",
    "main_train_candidate",
]

SUMMARY_COLUMNS = [
    "label",
    "n_samples",
    "n_train",
    "n_val",
    "n_test",
    "label_source",
    "total_parent_samples",
    "total_synthetic_samples",
    "skipped_line_defect_count",
    "class_imbalance_warning",
]

LABEL_ORDER = ["normal", "point_defect_like", "line_defect_like"]


def build_synthetic_labels(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    rng = random.Random(seed)
    _ensure_output_dirs(config)

    graph_samples = _read_pickle(Path(config["inputs"]["graph_samples_pkl"]))
    meta_rows = _read_csv(Path(config["inputs"]["graph_samples_meta_csv"]))
    stage4_summary_rows = _read_csv(Path(config["inputs"]["graph_samples_summary_csv"]))
    use_main_only = bool(config.get("synthetic", {}).get("use_main_train_candidate_only", True))
    parent_samples = [
        sample
        for sample in graph_samples
        if (not use_main_only) or bool(sample.get("main_train_candidate", False))
    ]
    qa_only_samples = [sample for sample in graph_samples if not bool(sample.get("main_train_candidate", False))]

    synthetic_samples: list[dict[str, Any]] = []
    skipped_line_defect_count = 0
    for parent in parent_samples:
        synthetic_samples.append(make_normal_sample(parent))
        synthetic_samples.append(make_point_defect_sample(parent, config, rng))
        line_sample = make_line_defect_sample(parent, config, rng)
        if line_sample is None:
            skipped_line_defect_count += 1
        else:
            synthetic_samples.append(line_sample)

    labels_rows = [label_row(sample) for sample in synthetic_samples]
    summary_rows, class_imbalance_warning = build_summary_rows(
        synthetic_samples,
        total_parent_samples=len(parent_samples),
        skipped_line_defect_count=skipped_line_defect_count,
    )
    example_samples = choose_examples(synthetic_samples, config, rng)
    image_cache = load_example_images(example_samples, config)
    example_png_status = write_synthetic_examples_png(
        Path(config["outputs"]["synthetic_examples_png"]),
        example_samples,
        image_cache,
        config,
    )
    write_synthetic_examples_html(
        Path(config["outputs"]["synthetic_examples_html"]),
        example_samples,
        config["outputs"]["synthetic_examples_png"],
        example_png_status,
    )

    _write_pickle(Path(config["outputs"]["synthetic_graph_samples_pkl"]), synthetic_samples)
    _write_csv(Path(config["outputs"]["synthetic_labels_csv"]), labels_rows, LABEL_COLUMNS)
    _write_csv(Path(config["outputs"]["synthetic_dataset_summary_csv"]), summary_rows, SUMMARY_COLUMNS)
    _write_summary_md(
        Path(config["outputs"]["summary_md"]),
        config,
        synthetic_samples,
        parent_samples,
        qa_only_samples,
        skipped_line_defect_count,
        class_imbalance_warning,
        stage4_summary_rows,
        meta_rows,
        example_png_status,
    )
    _append_ara_documents(
        config,
        synthetic_samples,
        parent_samples,
        qa_only_samples,
        skipped_line_defect_count,
        class_imbalance_warning,
    )

    label_counts = Counter(sample["label"] for sample in synthetic_samples)
    split_counts = Counter(sample["split"] for sample in synthetic_samples)
    return {
        "total_parent_samples": len(parent_samples),
        "total_synthetic_samples": len(synthetic_samples),
        "label_counts": dict(label_counts),
        "split_counts": dict(split_counts),
        "skipped_line_defect_count": skipped_line_defect_count,
        "class_imbalance_warning": class_imbalance_warning,
        "synthetic_graph_samples_pkl": str(Path(config["outputs"]["synthetic_graph_samples_pkl"])),
        "synthetic_labels_csv": str(Path(config["outputs"]["synthetic_labels_csv"])),
        "synthetic_dataset_summary_csv": str(Path(config["outputs"]["synthetic_dataset_summary_csv"])),
        "synthetic_examples_html": str(Path(config["outputs"]["synthetic_examples_html"])),
        "synthetic_examples_png": str(Path(config["outputs"]["synthetic_examples_png"]))
        if example_png_status == "written"
        else "",
        "summary_md": str(Path(config["outputs"]["summary_md"])),
    }


def make_normal_sample(parent: dict[str, Any]) -> dict[str, Any]:
    sample = base_synthetic_sample(parent, "normal")
    sample["label"] = "normal"
    sample["label_source"] = "synthetic_assumed_normal"
    sample["synthetic_operation"] = "none"
    sample["synthetic_nodes"] = []
    return sample


def make_point_defect_sample(
    parent: dict[str, Any], config: dict[str, Any], rng: random.Random
) -> dict[str, Any]:
    sample = base_synthetic_sample(parent, "point_defect_like")
    center_index = int(sample["center_node_local_index"])
    scale = float(config.get("synthetic", {}).get("defect_intensity_scale", 0.25))
    noise_std = float(config.get("synthetic", {}).get("feature_noise_std", 0.0))
    depress_feature_rows(sample["features"], [center_index], scale, noise_std, rng)
    sample["label"] = "point_defect_like"
    sample["label_source"] = "synthetic_intensity_depression_single_node"
    sample["synthetic_operation"] = "depress_center_node_feature"
    sample["synthetic_nodes"] = [center_index]
    return sample


def make_line_defect_sample(
    parent: dict[str, Any], config: dict[str, Any], rng: random.Random
) -> dict[str, Any] | None:
    sample = base_synthetic_sample(parent, "line_defect_like")
    min_nodes = int(config.get("synthetic", {}).get("line_min_nodes", 3))
    angle_tolerance = float(config.get("synthetic", {}).get("line_angle_tolerance_degrees", 12.0))
    synthetic_nodes = find_collinear_nodes_including_center(
        sample["rel_coords"],
        int(sample["center_node_local_index"]),
        min_nodes,
        angle_tolerance,
    )
    if len(synthetic_nodes) < min_nodes:
        return None
    scale = float(config.get("synthetic", {}).get("line_defect_intensity_scale", 0.25))
    noise_std = float(config.get("synthetic", {}).get("feature_noise_std", 0.0))
    depress_feature_rows(sample["features"], synthetic_nodes, scale, noise_std, rng)
    sample["label"] = "line_defect_like"
    sample["label_source"] = "synthetic_intensity_depression_collinear_nodes"
    sample["synthetic_operation"] = "depress_collinear_node_features"
    sample["synthetic_nodes"] = synthetic_nodes
    return sample


def base_synthetic_sample(parent: dict[str, Any], label_suffix: str) -> dict[str, Any]:
    parent_id = str(parent["sample_id"])
    sample = {
        "synthetic_sample_id": f"{parent_id}__{label_suffix}",
        "synthetic_parent_sample_id": parent_id,
        "image_id": parent["image_id"],
        "center_node_id": parent["center_node_id"],
        "node_ids": copy.deepcopy(parent["node_ids"]),
        "features": copy.deepcopy(parent["features"]),
        "coords": copy.deepcopy(parent["coords"]),
        "rel_coords": copy.deepcopy(parent["rel_coords"]),
        "edge_index": copy.deepcopy(parent["edge_index"]),
        "center_node_local_index": int(parent["center_node_local_index"]),
        "label": "",
        "label_source": "",
        "split": parent.get("split", "train"),
        "main_train_candidate": bool(parent.get("main_train_candidate", False)),
        "synthetic_operation": "",
        "synthetic_nodes": [],
    }
    return sample


def depress_feature_rows(
    features: list[list[float]],
    node_indices: list[int],
    scale: float,
    noise_std: float,
    rng: random.Random,
) -> None:
    for node_index in node_indices:
        if not (0 <= node_index < len(features)):
            continue
        row = []
        for value in features[node_index]:
            noisy = float(value) * scale
            if noise_std > 0:
                noisy += rng.gauss(0.0, noise_std)
            row.append(min(1.0, max(0.0, noisy)))
        features[node_index] = row


def find_collinear_nodes_including_center(
    rel_coords: list[list[float]],
    center_index: int,
    min_nodes: int,
    angle_tolerance_degrees: float,
) -> list[int]:
    if not (0 <= center_index < len(rel_coords)):
        return []
    center = rel_coords[center_index]
    vectors = []
    for index, coord in enumerate(rel_coords):
        if index == center_index:
            continue
        vx = float(coord[0]) - float(center[0])
        vy = float(coord[1]) - float(center[1])
        norm = math.hypot(vx, vy)
        if norm <= 1e-8:
            continue
        vectors.append((index, vx / norm, vy / norm))

    best: list[int] = []
    tolerance = math.radians(angle_tolerance_degrees)
    for _, ux, uy in vectors:
        candidate = [center_index]
        for node_index, vx, vy in vectors:
            dot = abs(max(-1.0, min(1.0, ux * vx + uy * vy)))
            angle = math.acos(dot)
            if angle <= tolerance:
                candidate.append(node_index)
        candidate = sorted(set(candidate))
        if len(candidate) > len(best):
            best = candidate
    if len(best) < min_nodes:
        return []
    return best


def label_row(sample: dict[str, Any]) -> dict[str, str]:
    return {
        "synthetic_sample_id": sample["synthetic_sample_id"],
        "synthetic_parent_sample_id": sample["synthetic_parent_sample_id"],
        "image_id": sample["image_id"],
        "split": sample["split"],
        "label": sample["label"],
        "label_source": sample["label_source"],
        "synthetic_operation": sample["synthetic_operation"],
        "n_nodes": str(len(sample["node_ids"])),
        "n_edges": str(len(sample["edge_index"][0])),
        "synthetic_nodes": "|".join(str(index) for index in sample["synthetic_nodes"]),
        "main_train_candidate": _bool_text(bool(sample["main_train_candidate"])),
    }


def build_summary_rows(
    synthetic_samples: list[dict[str, Any]],
    *,
    total_parent_samples: int,
    skipped_line_defect_count: int,
) -> tuple[list[dict[str, str]], str]:
    label_counts = Counter(sample["label"] for sample in synthetic_samples)
    max_count = max(label_counts.values(), default=0)
    min_count = min(label_counts.get(label, 0) for label in LABEL_ORDER)
    warning = ""
    if min_count < max_count:
        warning = (
            "line_defect_like_or_other_class_has_fewer_samples; "
            "recorded_without_oversampling"
        )
    rows = []
    for label in LABEL_ORDER:
        label_samples = [sample for sample in synthetic_samples if sample["label"] == label]
        split_counts = Counter(sample["split"] for sample in label_samples)
        label_sources = sorted({sample["label_source"] for sample in label_samples})
        rows.append(
            {
                "label": label,
                "n_samples": str(len(label_samples)),
                "n_train": str(split_counts.get("train", 0)),
                "n_val": str(split_counts.get("val", 0)),
                "n_test": str(split_counts.get("test", 0)),
                "label_source": "|".join(label_sources),
                "total_parent_samples": "",
                "total_synthetic_samples": "",
                "skipped_line_defect_count": "",
                "class_imbalance_warning": warning if label == "line_defect_like" else "",
            }
        )
    split_counts = Counter(sample["split"] for sample in synthetic_samples)
    rows.append(
        {
            "label": "__dataset__",
            "n_samples": str(len(synthetic_samples)),
            "n_train": str(split_counts.get("train", 0)),
            "n_val": str(split_counts.get("val", 0)),
            "n_test": str(split_counts.get("test", 0)),
            "label_source": "synthetic",
            "total_parent_samples": str(total_parent_samples),
            "total_synthetic_samples": str(len(synthetic_samples)),
            "skipped_line_defect_count": str(skipped_line_defect_count),
            "class_imbalance_warning": warning,
        }
    )
    return rows, warning


def choose_examples(
    synthetic_samples: list[dict[str, Any]], config: dict[str, Any], rng: random.Random
) -> list[dict[str, Any]]:
    target = int(config.get("synthetic", {}).get("examples_count", 12))
    selected = []
    used: set[str] = set()
    per_label_target = max(1, target // max(1, len(LABEL_ORDER)))
    for label in LABEL_ORDER:
        pool = [sample for sample in synthetic_samples if sample["label"] == label]
        rng.shuffle(pool)
        for sample in pool[:per_label_target]:
            selected.append(sample)
            used.add(sample["synthetic_sample_id"])
    if len(selected) < target:
        remaining = [sample for sample in synthetic_samples if sample["synthetic_sample_id"] not in used]
        rng.shuffle(remaining)
        selected.extend(remaining[: target - len(selected)])
    return selected[:target]


def load_example_images(samples: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    images_dir = Path(config.get("inputs", {}).get("images_dir", ""))
    cache: dict[str, dict[str, Any]] = {}
    for sample in samples:
        image_id = str(sample["image_id"])
        if image_id in cache:
            continue
        image_path = images_dir / f"{image_id}.png"
        if not image_path.exists():
            continue
        try:
            cache[image_id] = read_png_grayscale(image_path)
        except Exception:
            continue
    return cache


def write_synthetic_examples_png(
    path: Path,
    samples: list[dict[str, Any]],
    image_cache: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> str:
    if not samples:
        return "no_examples"
    crop_radius = int(config.get("synthetic", {}).get("example_crop_radius", 28))
    scale = int(config.get("synthetic", {}).get("example_scale", 4))
    tiles = []
    for sample in samples:
        image = image_cache.get(sample["image_id"])
        if image is not None:
            tiles.append(render_image_tile(image, sample, crop_radius, scale))
        else:
            tiles.append(render_coordinate_tile(sample, crop_radius, scale))
    if not tiles:
        return "no_renderable_examples"
    cols = min(4, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    tile_width = max(len(tile[0]) for tile in tiles)
    tile_height = max(len(tile) for tile in tiles)
    sheet = [[[245, 245, 245] for _ in range(cols * tile_width)] for _ in range(rows * tile_height)]
    for index, tile in enumerate(tiles):
        paste_tile(sheet, tile, (index % cols) * tile_width, (index // cols) * tile_height)
    write_rgb_png(path, sheet, len(sheet[0]), len(sheet))
    return "written"


def render_image_tile(
    image: dict[str, Any], sample: dict[str, Any], crop_radius: int, scale: int
) -> list[list[list[int]]]:
    pixels: list[bytearray] = image["pixels"]
    width = int(image["width"])
    height = int(image["height"])
    center = int(sample["center_node_local_index"])
    center_x, center_y = sample["coords"][center]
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
    draw_sample_graph(tile, sample, left, top, title_height, scale)
    return tile


def render_coordinate_tile(sample: dict[str, Any], crop_radius: int, scale: int) -> list[list[list[int]]]:
    size = max(2 * crop_radius * scale, 80)
    title_height = 10
    tile = [[[238, 238, 238] for _ in range(size)] for _ in range(size + title_height)]
    center = int(sample["center_node_local_index"])
    cx, cy = sample["coords"][center]
    left = cx - crop_radius
    top = cy - crop_radius
    draw_sample_graph(tile, sample, left, top, title_height, scale)
    return tile


def draw_sample_graph(
    tile: list[list[list[int]]],
    sample: dict[str, Any],
    left: float,
    top: float,
    title_height: int,
    scale: int,
) -> None:
    for src, dst in zip(sample["edge_index"][0], sample["edge_index"][1]):
        if not (0 <= src < len(sample["coords"]) and 0 <= dst < len(sample["coords"])):
            continue
        x0 = int(round((sample["coords"][src][0] - left) * scale))
        y0 = title_height + int(round((sample["coords"][src][1] - top) * scale))
        x1 = int(round((sample["coords"][dst][0] - left) * scale))
        y1 = title_height + int(round((sample["coords"][dst][1] - top) * scale))
        draw_line(tile, x0, y0, x1, y1, [0, 96, 255])
    synthetic_nodes = set(int(index) for index in sample.get("synthetic_nodes", []))
    center = int(sample["center_node_local_index"])
    for index, (x, y) in enumerate(sample["coords"]):
        color = [255, 0, 0]
        radius = 1.6
        if index in synthetic_nodes:
            color = [0, 255, 120]
            radius = 2.7
        if index == center:
            color = [255, 220, 0] if index not in synthetic_nodes else [0, 255, 255]
            radius = 2.8
        draw_filled_circle(
            tile,
            (float(x) - left) * scale,
            title_height + (float(y) - top) * scale,
            radius,
            color,
        )


def paste_tile(sheet: list[list[list[int]]], tile: list[list[list[int]]], x0: int, y0: int) -> None:
    for y, row in enumerate(tile):
        for x, value in enumerate(row):
            sheet[y0 + y][x0 + x] = value[:]


def write_synthetic_examples_html(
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
            f"<td>{html.escape(sample['synthetic_sample_id'])}</td>"
            f"<td>{html.escape(sample['label'])}</td>"
            f"<td>{html.escape(sample['label_source'])}</td>"
            f"<td>{html.escape(sample['image_id'])}</td>"
            f"<td>{len(sample['node_ids'])}</td>"
            f"<td>{len(sample['edge_index'][0])}</td>"
            f"<td>{html.escape('|'.join(str(i) for i in sample['synthetic_nodes']))}</td>"
            "</tr>"
        )
    image_html = ""
    if png_status == "written":
        image_html = f"<img src=\"{Path(examples_png).name}\" alt=\"synthetic graph examples\">"
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Stage 5 Synthetic Graph Label Examples</title>
<style>
body {{ font-family: Georgia, serif; margin: 24px; background: #f4efe5; color: #17140f; }}
img {{ max-width: 100%; border: 1px solid #b8aa91; background: #fff; }}
table {{ border-collapse: collapse; margin-top: 18px; width: 100%; font-size: 13px; }}
th, td {{ border: 1px solid #c9bda8; padding: 6px 8px; text-align: left; }}
th {{ background: #efe3cf; }}
</style>
</head>
<body>
<h1>Stage 5 Synthetic Graph Label Examples</h1>
<p>These labels are synthetic and are not real defect ground truth. Green/cyan nodes are intensity-depressed synthetic nodes.</p>
<p>PNG status: {html.escape(png_status)}</p>
{image_html}
<table>
<thead><tr><th>synthetic_sample_id</th><th>label</th><th>label_source</th><th>image_id</th><th>n_nodes</th><th>n_edges</th><th>synthetic_nodes</th></tr></thead>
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


def _write_summary_md(
    path: Path,
    config: dict[str, Any],
    synthetic_samples: list[dict[str, Any]],
    parent_samples: list[dict[str, Any]],
    qa_only_samples: list[dict[str, Any]],
    skipped_line_defect_count: int,
    class_imbalance_warning: str,
    stage4_summary_rows: list[dict[str, str]],
    meta_rows: list[dict[str, str]],
    example_png_status: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    label_counts = Counter(sample["label"] for sample in synthetic_samples)
    split_counts = Counter(sample["split"] for sample in synthetic_samples)
    qa_examples = [sample.get("sample_id", "") for sample in qa_only_samples[: int(config.get("synthetic", {}).get("qa_summary_examples", 3))]]
    text = f"""# Stage 5 Synthetic Label Dataset Summary

## Scope
This stage builds a synthetic classification dataset from Stage 4 graph samples.
It does not run EGNN, train models, compute metrics, or create real defect
ground truth labels.

## Label Boundary
- There are no real normal / defect / vacancy expert labels in the current
  project.
- This stage constructs a synthetic classification dataset.
- normal means synthetic_assumed_normal and is not expert-confirmed true normal.
- point_defect_like and line_defect_like are created by depressing node 9D
  grayscale features.
- The dataset can validate EGNN training code, coordinate inputs, graph
  pipeline wiring, and ablation flow.
- It cannot claim reproduction of real MoS2 vacancy classification F1.
- Real defect images and expert/manual labels are required to approach the
  original paper's defect-recognition claims.

## Method
- Parent samples: only main_train_candidate=true graph samples by default.
- normal: copy parent sample without feature changes.
- point_defect_like: depress center node 9D feature by defect_intensity_scale.
- line_defect_like: depress at least 3 near-collinear nodes including the center
  when such nodes are found; otherwise skip that line synthesis.
- Split is inherited from each parent sample, so all synthetic versions of one
  parent remain in the same split.

## Results
- total_parent_samples: {len(parent_samples)}
- total_synthetic_samples: {len(synthetic_samples)}
- normal: {label_counts.get('normal', 0)}
- point_defect_like: {label_counts.get('point_defect_like', 0)}
- line_defect_like: {label_counts.get('line_defect_like', 0)}
- train: {split_counts.get('train', 0)}
- val: {split_counts.get('val', 0)}
- test: {split_counts.get('test', 0)}
- skipped_line_defect_count: {skipped_line_defect_count}
- class_imbalance_warning: {class_imbalance_warning or 'none'}
- QA_only_reference_examples_not_used_for_synthetic_dataset: {', '.join(qa_examples)}
- synthetic_graph_samples_pkl: {config["outputs"]["synthetic_graph_samples_pkl"]}
- synthetic_labels_csv: {config["outputs"]["synthetic_labels_csv"]}
- synthetic_dataset_summary_csv: {config["outputs"]["synthetic_dataset_summary_csv"]}
- synthetic_examples_html: {config["outputs"]["synthetic_examples_html"]}
- synthetic_examples_png_status: {example_png_status}

## Stage 4 Input Check
- stage4_summary_rows: {len(stage4_summary_rows)}
- stage4_meta_rows: {len(meta_rows)}

## Guardrails
Do not treat synthetic labels as real vacancy / defect ground truth. Do not
claim real defect-recognition performance from this dataset.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def _append_ara_documents(
    config: dict[str, Any],
    synthetic_samples: list[dict[str, Any]],
    parent_samples: list[dict[str, Any]],
    qa_only_samples: list[dict[str, Any]],
    skipped_line_defect_count: int,
    class_imbalance_warning: str,
) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    label_counts = Counter(sample["label"] for sample in synthetic_samples)
    split_counts = Counter(sample["split"] for sample in synthetic_samples)
    section = f"""

## Stage 5 Synthetic Label Dataset - {timestamp}

### Goal
Build a synthetic graph classification dataset from Stage 4
main_train_candidate=true samples.

### Results
- total_parent_samples: {len(parent_samples)}
- total_synthetic_samples: {len(synthetic_samples)}
- label_counts: {dict(label_counts)}
- split_counts: {dict(split_counts)}
- skipped_line_defect_count: {skipped_line_defect_count}
- class_imbalance_warning: {class_imbalance_warning or 'none'}
- synthetic_graph_samples_pkl: {config["outputs"]["synthetic_graph_samples_pkl"]}
- synthetic_labels_csv: {config["outputs"]["synthetic_labels_csv"]}
- synthetic_dataset_summary_csv: {config["outputs"]["synthetic_dataset_summary_csv"]}

### Label Boundary
All labels are synthetic. normal is assumed normal, point_defect_like and
line_defect_like are generated by 9D feature intensity depression. These labels
are not real defect or vacancy ground truth.

### Guardrails
This stage did not run EGNN, ResNet, model training, or metrics. QA-only samples
were not used for the first synthetic training dataset.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["egnn_defect_classification"]),
        "# egnn-defect-classification\n",
        f"""

## Stage 5 Synthetic Labels Available
- Config: configs/stage5_synthetic_labels.yaml.
- Script: scripts/stage5_build_synthetic_labels.py.
- Input: outputs/stage4/graph_samples/graph_samples.pkl.
- Output: {config["outputs"]["synthetic_graph_samples_pkl"]}.
- Labels: normal, point_defect_like, line_defect_like.
- label_source is preserved for every sample and marks all labels as synthetic.
- This dataset is suitable for engineering validation of EGNN training,
  coordinate/no-coordinate ablation, and graph pipeline wiring.
- It is not evidence of real vacancy / defect detection performance.
""",
    )
    _write_claims(Path(ara["claims_path"]))
    _update_task_graph(Path(ara["task_graph_path"]))


def _write_claims(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = """# Claims

## Can Claim
- Built a synthetic graph classification dataset that can be used for EGNN
  engineering training.
- Preserved label_source to distinguish synthetic labels from real labels.
- Prepared inputs for later with-coordinate / without-coordinate ablation.

## Cannot Claim
- Cannot claim these synthetic labels are real vacancy / defect ground truth.
- Cannot claim reproduction of the original paper's real defect-recognition
  performance.
- Cannot claim line_defect_like is equivalent to a real S vacancy line.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def _update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            """version: 1
project: TEM-Graph-ARA-Repro
status: stage5_synthetic_labels_complete
nodes:
  - id: stage5_synthetic_label_generation
    title: Synthetic graph classification labels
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
            lines[index] = "status: stage5_synthetic_labels_complete"
            break
    text = "\n".join(lines) + "\n"
    text = text.replace("  - id: stage5_egnn_defect_classification", "  - id: stage6_egnn_defect_classification")
    text = text.replace("  - id: stage6_ara_reproduction_report", "  - id: stage7_ara_reproduction_report")
    text = text.replace(
        "  - id: stage6_egnn_defect_classification\n"
        "    title: EGNN and ResNet comparison experiments\n"
        "    status: pending",
        "  - id: stage5_synthetic_label_generation\n"
        "    title: Synthetic graph classification labels\n"
        "    status: completed\n"
        "    outputs:\n"
        "      - outputs/stage5/synthetic_graph_samples.pkl\n"
        "      - outputs/stage5/synthetic_labels.csv\n"
        "      - outputs/stage5/synthetic_dataset_summary.csv\n"
        "      - outputs/stage5/synthetic_examples.html\n"
        "      - outputs/stage5/stage5_summary.md\n"
        "  - id: stage6_egnn_defect_classification\n"
        "    title: EGNN and ResNet comparison experiments\n"
        "    status: pending",
        1,
    )
    text = text.replace(
        "  - from: stage4_feature_and_weak_label_generation\n"
        "    to: stage6_egnn_defect_classification\n",
        "  - from: stage4_feature_and_weak_label_generation\n"
        "    to: stage5_synthetic_label_generation\n"
        "  - from: stage5_synthetic_label_generation\n"
        "    to: stage6_egnn_defect_classification\n",
        1,
    )
    text = text.replace(
        "  - from: stage4_feature_and_weak_label_generation\n"
        "    to: stage5_egnn_defect_classification\n",
        "  - from: stage4_feature_and_weak_label_generation\n"
        "    to: stage5_synthetic_label_generation\n"
        "  - from: stage5_synthetic_label_generation\n"
        "    to: stage6_egnn_defect_classification\n",
        1,
    )
    text = text.replace(
        "  - from: stage6_egnn_defect_classification\n"
        "    to: stage7_ara_reproduction_report\n",
        "  - from: stage6_egnn_defect_classification\n"
        "    to: stage7_ara_reproduction_report\n",
        1,
    )
    text = text.replace(
        "  - from: stage5_egnn_defect_classification\n"
        "    to: stage7_ara_reproduction_report\n",
        "  - from: stage6_egnn_defect_classification\n"
        "    to: stage7_ara_reproduction_report\n",
        1,
    )
    text = text.replace(
        "  - from: stage5_egnn_defect_classification\n"
        "    to: stage6_ara_reproduction_report\n",
        "  - from: stage6_egnn_defect_classification\n"
        "    to: stage7_ara_reproduction_report\n",
        1,
    )
    text = text.replace(
        "  - from: stage6_egnn_defect_classification\n"
        "    to: stage6_ara_reproduction_report\n",
        "  - from: stage6_egnn_defect_classification\n"
        "    to: stage7_ara_reproduction_report\n",
        1,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def _ensure_output_dirs(config: dict[str, Any]) -> None:
    for value in config["outputs"].values():
        Path(value).parent.mkdir(parents=True, exist_ok=True)


def _read_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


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


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage 5 synthetic graph labels")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    result = build_synthetic_labels(args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
