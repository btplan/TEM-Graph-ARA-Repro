"""Build geometry-sensitive synthetic graph labels from Stage 4 samples."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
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
from tem_graph_ara.stage2_position_centers import draw_filled_circle, write_rgb_png


LABEL_COLUMNS = [
    "geometry_sample_id",
    "geometry_parent_sample_id",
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
    "total_geometry_samples",
    "skipped_line_distortion_count",
    "class_imbalance_warning",
    "feature_unchanged_check_pass",
]

LABEL_ORDER = ["geometry_normal", "point_distortion_like", "line_distortion_like"]


def build_geometry_sensitive_labels(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    rng = random.Random(seed)
    _ensure_output_dirs(config)
    parent_all = _read_pickle(Path(config["inputs"]["graph_samples_pkl"]))
    parent_samples = [sample for sample in parent_all if bool(sample.get("main_train_candidate", False))]
    median_by_image = read_median_nn_by_image(Path(config["inputs"]["graph_stats_csv"]))

    geometry_samples: list[dict[str, Any]] = []
    skipped_line_distortion_count = 0
    for parent in parent_samples:
        median_nn = median_by_image.get(str(parent["image_id"]), estimate_median_nn(parent))
        geometry_samples.append(make_geometry_normal(parent))
        geometry_samples.append(make_point_distortion(parent, config, median_nn, seed))
        line_sample = make_line_distortion(parent, config, median_nn)
        if line_sample is None:
            skipped_line_distortion_count += 1
        else:
            geometry_samples.append(line_sample)

    feature_check_pass = feature_unchanged_check(parent_samples, geometry_samples)
    labels_rows = [label_row(sample) for sample in geometry_samples]
    summary_rows, class_imbalance_warning = build_summary_rows(
        geometry_samples,
        total_parent_samples=len(parent_samples),
        skipped_line_distortion_count=skipped_line_distortion_count,
        feature_check_pass=feature_check_pass,
    )
    examples = choose_examples(geometry_samples, config, rng)
    png_status = write_examples_png(Path(config["outputs"]["geometry_examples_png"]), examples, config)
    write_examples_html(
        Path(config["outputs"]["geometry_examples_html"]),
        examples,
        config["outputs"]["geometry_examples_png"],
        png_status,
    )

    _write_pickle(Path(config["outputs"]["geometry_graph_samples_pkl"]), geometry_samples)
    _write_csv(Path(config["outputs"]["geometry_labels_csv"]), labels_rows, LABEL_COLUMNS)
    _write_csv(Path(config["outputs"]["geometry_dataset_summary_csv"]), summary_rows, SUMMARY_COLUMNS)
    write_summary_md(
        Path(config["outputs"]["summary_md"]),
        config,
        geometry_samples,
        parent_samples,
        skipped_line_distortion_count,
        class_imbalance_warning,
        feature_check_pass,
        png_status,
    )
    append_ara_documents(
        config,
        geometry_samples,
        parent_samples,
        skipped_line_distortion_count,
        class_imbalance_warning,
        feature_check_pass,
    )

    label_counts = Counter(sample["label"] for sample in geometry_samples)
    split_counts = Counter(sample["split"] for sample in geometry_samples)
    return {
        "total_parent_samples": len(parent_samples),
        "total_geometry_samples": len(geometry_samples),
        "label_counts": dict(label_counts),
        "split_counts": dict(split_counts),
        "skipped_line_distortion_count": skipped_line_distortion_count,
        "class_imbalance_warning": class_imbalance_warning,
        "feature_unchanged_check_pass": feature_check_pass,
        "geometry_graph_samples_pkl": str(Path(config["outputs"]["geometry_graph_samples_pkl"])),
        "geometry_labels_csv": str(Path(config["outputs"]["geometry_labels_csv"])),
        "geometry_dataset_summary_csv": str(Path(config["outputs"]["geometry_dataset_summary_csv"])),
        "geometry_examples_html": str(Path(config["outputs"]["geometry_examples_html"])),
        "geometry_examples_png": str(Path(config["outputs"]["geometry_examples_png"])) if png_status == "written" else "",
        "summary_md": str(Path(config["outputs"]["summary_md"])),
    }


def make_geometry_normal(parent: dict[str, Any]) -> dict[str, Any]:
    sample = base_geometry_sample(parent, "geometry_normal")
    sample["label"] = "geometry_normal"
    sample["label_source"] = "synthetic_geometry_original"
    sample["synthetic_operation"] = "none"
    sample["synthetic_nodes"] = []
    return sample


def make_point_distortion(
    parent: dict[str, Any],
    config: dict[str, Any],
    median_nn_distance: float,
    seed: int,
) -> dict[str, Any]:
    sample = base_geometry_sample(parent, "point_distortion_like")
    node_index = int(sample["center_node_local_index"])
    scale = float(config.get("geometry", {}).get("distortion_scale", 0.35))
    ux, uy = deterministic_unit_vector(f"{seed}:{sample['geometry_parent_sample_id']}:point")
    apply_rel_shift(sample, [node_index], ux * scale, uy * scale, median_nn_distance)
    sample["label"] = "point_distortion_like"
    sample["label_source"] = "synthetic_geometry_single_node_displacement"
    sample["synthetic_operation"] = "displace_single_node_coordinate"
    sample["synthetic_nodes"] = [node_index]
    return sample


def make_line_distortion(
    parent: dict[str, Any],
    config: dict[str, Any],
    median_nn_distance: float,
) -> dict[str, Any] | None:
    sample = base_geometry_sample(parent, "line_distortion_like")
    min_nodes = int(config.get("geometry", {}).get("line_min_nodes", 3))
    tolerance = float(config.get("geometry", {}).get("line_angle_tolerance_degrees", 12.0))
    line = find_collinear_nodes_with_direction(
        sample["rel_coords"],
        int(sample["center_node_local_index"]),
        min_nodes,
        tolerance,
    )
    if line is None:
        return None
    line_nodes, direction = line
    ux, uy = direction
    px, py = -uy, ux
    scale = float(config.get("geometry", {}).get("line_shift_scale", 0.25))
    apply_rel_shift(sample, line_nodes, px * scale, py * scale, median_nn_distance)
    sample["label"] = "line_distortion_like"
    sample["label_source"] = "synthetic_geometry_collinear_node_distortion"
    sample["synthetic_operation"] = "distort_collinear_node_coordinates"
    sample["synthetic_nodes"] = line_nodes
    return sample


def base_geometry_sample(parent: dict[str, Any], label_suffix: str) -> dict[str, Any]:
    parent_id = str(parent["sample_id"])
    return {
        "geometry_sample_id": f"{parent_id}__{label_suffix}",
        "geometry_parent_sample_id": parent_id,
        "image_id": parent["image_id"],
        "center_node_id": parent["center_node_id"],
        "node_ids": copy.deepcopy(parent["node_ids"]),
        "features": copy.deepcopy(parent["features"]),
        "coords": copy.deepcopy(parent["coords"]),
        "rel_coords": copy.deepcopy(parent["rel_coords"]),
        "original_coords": copy.deepcopy(parent["coords"]),
        "original_rel_coords": copy.deepcopy(parent["rel_coords"]),
        "edge_index": copy.deepcopy(parent["edge_index"]),
        "center_node_local_index": int(parent["center_node_local_index"]),
        "label": "",
        "label_source": "",
        "split": parent.get("split", "train"),
        "main_train_candidate": bool(parent.get("main_train_candidate", False)),
        "synthetic_operation": "",
        "synthetic_nodes": [],
    }


def apply_rel_shift(
    sample: dict[str, Any],
    node_indices: list[int],
    dx_rel: float,
    dy_rel: float,
    median_nn_distance: float,
) -> None:
    dx_abs = dx_rel * median_nn_distance
    dy_abs = dy_rel * median_nn_distance
    for index in node_indices:
        if not (0 <= index < len(sample["rel_coords"])):
            continue
        sample["rel_coords"][index][0] = float(sample["rel_coords"][index][0]) + dx_rel
        sample["rel_coords"][index][1] = float(sample["rel_coords"][index][1]) + dy_rel
        sample["coords"][index][0] = float(sample["coords"][index][0]) + dx_abs
        sample["coords"][index][1] = float(sample["coords"][index][1]) + dy_abs


def find_collinear_nodes_with_direction(
    rel_coords: list[list[float]],
    center_index: int,
    min_nodes: int,
    angle_tolerance_degrees: float,
) -> tuple[list[int], tuple[float, float]] | None:
    if not (0 <= center_index < len(rel_coords)):
        return None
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
    tolerance = math.radians(angle_tolerance_degrees)
    best_nodes: list[int] = []
    best_direction = (1.0, 0.0)
    for _, ux, uy in vectors:
        nodes = [center_index]
        for node_index, vx, vy in vectors:
            dot = abs(max(-1.0, min(1.0, ux * vx + uy * vy)))
            if math.acos(dot) <= tolerance:
                nodes.append(node_index)
        nodes = sorted(set(nodes))
        if len(nodes) > len(best_nodes):
            best_nodes = nodes
            best_direction = (ux, uy)
    if len(best_nodes) < min_nodes:
        return None
    return best_nodes, best_direction


def deterministic_unit_vector(key: str) -> tuple[float, float]:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    fraction = int(digest[:12], 16) / float(16**12)
    angle = 2.0 * math.pi * fraction
    return math.cos(angle), math.sin(angle)


def feature_unchanged_check(parent_samples: list[dict[str, Any]], geometry_samples: list[dict[str, Any]]) -> bool:
    parent_by_id = {sample["sample_id"]: sample for sample in parent_samples}
    for sample in geometry_samples:
        parent = parent_by_id.get(sample["geometry_parent_sample_id"])
        if parent is None or sample["features"] != parent["features"]:
            return False
    return True


def label_row(sample: dict[str, Any]) -> dict[str, str]:
    return {
        "geometry_sample_id": sample["geometry_sample_id"],
        "geometry_parent_sample_id": sample["geometry_parent_sample_id"],
        "image_id": sample["image_id"],
        "split": sample["split"],
        "label": sample["label"],
        "label_source": sample["label_source"],
        "synthetic_operation": sample["synthetic_operation"],
        "n_nodes": str(len(sample["node_ids"])),
        "n_edges": str(len(sample["edge_index"][0])),
        "synthetic_nodes": "|".join(str(index) for index in sample["synthetic_nodes"]),
        "main_train_candidate": bool_text(bool(sample["main_train_candidate"])),
    }


def build_summary_rows(
    geometry_samples: list[dict[str, Any]],
    *,
    total_parent_samples: int,
    skipped_line_distortion_count: int,
    feature_check_pass: bool,
) -> tuple[list[dict[str, str]], str]:
    counts = Counter(sample["label"] for sample in geometry_samples)
    max_count = max(counts.values(), default=0)
    min_count = min(counts.get(label, 0) for label in LABEL_ORDER)
    warning = ""
    if min_count < max_count:
        warning = "line_distortion_like_or_other_class_has_fewer_samples; recorded_without_oversampling"
    rows = []
    for label in LABEL_ORDER:
        label_samples = [sample for sample in geometry_samples if sample["label"] == label]
        split_counts = Counter(sample["split"] for sample in label_samples)
        sources = sorted({sample["label_source"] for sample in label_samples})
        rows.append(
            {
                "label": label,
                "n_samples": str(len(label_samples)),
                "n_train": str(split_counts.get("train", 0)),
                "n_val": str(split_counts.get("val", 0)),
                "n_test": str(split_counts.get("test", 0)),
                "label_source": "|".join(sources),
                "total_parent_samples": "",
                "total_geometry_samples": "",
                "skipped_line_distortion_count": "",
                "class_imbalance_warning": warning if label == "line_distortion_like" else "",
                "feature_unchanged_check_pass": "",
            }
        )
    split_counts = Counter(sample["split"] for sample in geometry_samples)
    rows.append(
        {
            "label": "__dataset__",
            "n_samples": str(len(geometry_samples)),
            "n_train": str(split_counts.get("train", 0)),
            "n_val": str(split_counts.get("val", 0)),
            "n_test": str(split_counts.get("test", 0)),
            "label_source": "synthetic_geometry",
            "total_parent_samples": str(total_parent_samples),
            "total_geometry_samples": str(len(geometry_samples)),
            "skipped_line_distortion_count": str(skipped_line_distortion_count),
            "class_imbalance_warning": warning,
            "feature_unchanged_check_pass": bool_text(feature_check_pass),
        }
    )
    return rows, warning


def choose_examples(samples: list[dict[str, Any]], config: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    target = int(config.get("geometry", {}).get("examples_count", 12))
    selected = []
    used: set[str] = set()
    per_label = max(1, target // len(LABEL_ORDER))
    for label in LABEL_ORDER:
        pool = [sample for sample in samples if sample["label"] == label]
        rng.shuffle(pool)
        for sample in pool[:per_label]:
            selected.append(sample)
            used.add(sample["geometry_sample_id"])
    if len(selected) < target:
        remaining = [sample for sample in samples if sample["geometry_sample_id"] not in used]
        rng.shuffle(remaining)
        selected.extend(remaining[: target - len(selected)])
    return selected[:target]


def write_examples_png(path: Path, samples: list[dict[str, Any]], config: dict[str, Any]) -> str:
    if not samples:
        return "no_examples"
    scale = int(config.get("geometry", {}).get("example_scale", 26))
    tiles = [render_geometry_tile(sample, scale) for sample in samples]
    cols = min(4, len(tiles))
    tile_width = max(len(tile[0]) for tile in tiles)
    tile_height = max(len(tile) for tile in tiles)
    rows = math.ceil(len(tiles) / cols)
    sheet = [[[245, 245, 245] for _ in range(cols * tile_width)] for _ in range(rows * tile_height)]
    for index, tile in enumerate(tiles):
        paste_tile(sheet, tile, (index % cols) * tile_width, (index // cols) * tile_height)
    write_rgb_png(path, sheet, len(sheet[0]), len(sheet))
    return "written"


def render_geometry_tile(sample: dict[str, Any], scale: int) -> list[list[list[int]]]:
    coords = sample["rel_coords"]
    original_coords = sample.get("original_rel_coords", coords)
    all_coords = list(coords) + list(original_coords)
    xs = [float(coord[0]) for coord in all_coords]
    ys = [float(coord[1]) for coord in all_coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1e-6)
    size = 170
    pad = 20
    tile = [[[255, 255, 255] for _ in range(size)] for _ in range(size)]

    def project_coord(coord: list[float]) -> tuple[int, int]:
        x = int(pad + (float(coord[0]) - min_x) / span * (size - 2 * pad))
        y = int(pad + (float(coord[1]) - min_y) / span * (size - 2 * pad))
        return x, y

    for src, dst in zip(sample["edge_index"][0], sample["edge_index"][1]):
        if 0 <= src < len(coords) and 0 <= dst < len(coords):
            x0, y0 = project_coord(coords[src])
            x1, y1 = project_coord(coords[dst])
            draw_line(tile, x0, y0, x1, y1, [0, 96, 255])
    synthetic_nodes = set(sample["synthetic_nodes"])
    for index in sorted(synthetic_nodes):
        if 0 <= index < len(coords) and 0 <= index < len(original_coords):
            old_x, old_y = project_coord(original_coords[index])
            new_x, new_y = project_coord(coords[index])
            if (old_x, old_y) != (new_x, new_y):
                draw_filled_circle(tile, old_x, old_y, 2.0, [145, 145, 145])
                draw_line(tile, old_x, old_y, new_x, new_y, [0, 130, 90])
    center = int(sample["center_node_local_index"])
    for index in range(len(coords)):
        color = [255, 0, 0]
        if index in synthetic_nodes:
            color = [0, 180, 60]
        if index == center:
            color = [255, 210, 0] if index not in synthetic_nodes else [0, 210, 210]
        x, y = project_coord(coords[index])
        draw_filled_circle(tile, x, y, 3.0, color)
    return tile


def write_examples_html(path: Path, samples: list[dict[str, Any]], png_path: str, png_status: str) -> None:
    rows = []
    for sample in samples:
        rows.append(
            "<tr>"
            f"<td>{html.escape(sample['geometry_sample_id'])}</td>"
            f"<td>{html.escape(sample['label'])}</td>"
            f"<td>{html.escape(sample['image_id'])}</td>"
            f"<td>{len(sample['node_ids'])}</td>"
            f"<td>{len(sample['edge_index'][0])}</td>"
            f"<td>{html.escape('|'.join(str(i) for i in sample['synthetic_nodes']))}</td>"
            "</tr>"
        )
    image_html = f"<img src=\"{Path(png_path).name}\" alt=\"geometry synthetic examples\">" if png_status == "written" else ""
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Stage 7 Geometry Synthetic Examples</title>
<style>
body {{ font-family: Georgia, serif; margin: 24px; background: #f4efe5; color: #17140f; }}
img {{ max-width: 100%; border: 1px solid #b8aa91; }}
table {{ border-collapse: collapse; margin-top: 18px; font-size: 13px; }}
th, td {{ border: 1px solid #c9bda8; padding: 6px 8px; }}
th {{ background: #efe3cf; }}
</style></head>
<body>
<h1>Stage 7 Geometry-Sensitive Synthetic Examples</h1>
<p>These are synthetic geometry labels, not real defect labels. Green/cyan nodes are coordinate-distorted nodes; gray marks the original position and green lines show coordinate displacement.</p>
<p>PNG status: {html.escape(png_status)}</p>
{image_html}
<table>
<thead><tr><th>geometry_sample_id</th><th>label</th><th>image_id</th><th>n_nodes</th><th>n_edges</th><th>synthetic_nodes</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
</body></html>
""",
        encoding="utf-8",
        newline="\n",
    )


def write_summary_md(
    path: Path,
    config: dict[str, Any],
    samples: list[dict[str, Any]],
    parents: list[dict[str, Any]],
    skipped_line: int,
    warning: str,
    feature_check: bool,
    png_status: str,
) -> None:
    counts = Counter(sample["label"] for sample in samples)
    splits = Counter(sample["split"] for sample in samples)
    text = f"""# Stage 7 Geometry-Sensitive Synthetic Dataset Summary

## Scope
Stage 6b showed that the Stage 5 intensity-based synthetic task suffers from
cross-image brightness domain shift. Stage 7 changes the synthetic task to a
geometry-sensitive synthetic task.

## Method
- Uses only Stage 4 main_train_candidate=true parent graph samples.
- Does not modify 9D intensity features.
- Does not delete nodes, delete edges, or change edge_index.
- Labels are created from coords / rel_coords perturbations while features and
  graph connectivity are preserved.
- This task tests whether spatial coordinates as input can help identify
  geometric distortion in an engineering setting.

## Label Boundary
- geometry_normal, point_distortion_like, and line_distortion_like are synthetic
  geometry labels.
- They are not real vacancy / defect labels.
- This stage cannot claim real TEM defect recognition performance.

## Results
- total_parent_samples: {len(parents)}
- total_geometry_samples: {len(samples)}
- geometry_normal: {counts.get('geometry_normal', 0)}
- point_distortion_like: {counts.get('point_distortion_like', 0)}
- line_distortion_like: {counts.get('line_distortion_like', 0)}
- train: {splits.get('train', 0)}
- val: {splits.get('val', 0)}
- test: {splits.get('test', 0)}
- skipped_line_distortion_count: {skipped_line}
- class_imbalance_warning: {warning or 'none'}
- feature_unchanged_check_pass: {bool_text(feature_check)}
- geometry_graph_samples_pkl: {config['outputs']['geometry_graph_samples_pkl']}
- geometry_labels_csv: {config['outputs']['geometry_labels_csv']}
- geometry_dataset_summary_csv: {config['outputs']['geometry_dataset_summary_csv']}
- geometry_examples_html: {config['outputs']['geometry_examples_html']}
- geometry_examples_png_status: {png_status}

## Guardrails
If a without-coordinates model performs well on this dataset, that suggests
leakage through edge_index or another non-coordinate field and must be diagnosed.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def append_ara_documents(
    config: dict[str, Any],
    samples: list[dict[str, Any]],
    parents: list[dict[str, Any]],
    skipped_line: int,
    warning: str,
    feature_check: bool,
) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    counts = Counter(sample["label"] for sample in samples)
    section = f"""

## Stage 7 Geometry-Sensitive Synthetic Dataset - {timestamp}

### Goal
Build a geometry-sensitive synthetic classification dataset that changes
coords / rel_coords while keeping 9D features unchanged.

### Results
- total_parent_samples: {len(parents)}
- total_geometry_samples: {len(samples)}
- label_counts: {dict(counts)}
- skipped_line_distortion_count: {skipped_line}
- class_imbalance_warning: {warning or 'none'}
- feature_unchanged_check_pass: {bool_text(feature_check)}

### Guardrails
No EGNN training, ResNet baseline, Stage 5 mutation, or real defect claim was
performed.
"""
    append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    append_text(
        Path(ara["skills"]["egnn_defect_classification"]),
        "# egnn-defect-classification\n",
        f"""

## Stage 7 Geometry-Sensitive Synthetic Labels
- Config: configs/stage7_geometry_sensitive_labels.yaml.
- Script: scripts/stage7_build_geometry_sensitive_labels.py.
- Output: {config['outputs']['geometry_graph_samples_pkl']}.
- Features and edge_index are preserved from parent samples.
- Labels are generated from coordinate perturbations and use
  synthetic_geometry_* label_source values.
- This dataset is prepared for a later coordinate / no-coordinate EGNN
  ablation; it is not a real defect dataset.
""",
    )
    write_claims(Path(ara["claims_path"]))
    update_task_graph(Path(ara["task_graph_path"]))


def write_claims(path: Path) -> None:
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Claims\n"
    text = """# Claims

## Can Claim
- Built a synthetic graph classification dataset that can be used for EGNN
  engineering training.
- Preserved label_source to distinguish synthetic labels from real labels.
- Prepared inputs for later with-coordinate / without-coordinate ablation.
- Completed synthetic graph classification EGNN engineering training.
- Implemented with-coordinate / without-coordinate EGNN ablation.
- Produced auditable train/val/test metrics, confusion matrices, and training
  curves.
- EGNN training, evaluation, and ablation code chain has run end to end.
- Found cross-image generalization issues in the current synthetic dataset.
- Recorded normal_f1=0 failure cases.
- Built a geometry-sensitive synthetic dataset.
- Avoided intensity depression as the main label signal in the geometry dataset.
- Prepared a more appropriate dataset for coordinate ablation.

## Cannot Claim
- Cannot claim these synthetic labels are real vacancy / defect ground truth.
- Cannot claim reproduction of the original paper's real defect-recognition
  performance.
- Cannot claim line_defect_like is equivalent to a real S vacancy line.
- Cannot claim synthetic label is a real TEM defect label.
- Cannot claim coordinate ablation results are equivalent to the original paper
  unless a later task is geometry-sensitive enough.
- Cannot claim the current model reliably recognizes normal / defect.
- Cannot claim current test metrics represent real TEM defect recognition
  performance.
- Cannot claim geometry_distortion_like is equivalent to a real vacancy line.
- Cannot claim this is expert-labeled defect data.
- Cannot claim results on this dataset represent real TEM defect-recognition
  performance.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("version: 1\nproject: TEM-Graph-ARA-Repro\nstatus: stage7_geometry_dataset_complete\n", encoding="utf-8", newline="\n")
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("status: "):
            lines[index] = "status: stage7_geometry_dataset_complete"
            break
    text = "\n".join(lines) + "\n"
    if "id: stage7_geometry_sensitive_dataset" not in text:
        marker = "  - id: stage7_ara_reproduction_report\n"
        node = (
            "  - id: stage7_geometry_sensitive_dataset\n"
            "    title: Geometry-sensitive synthetic coordinate task\n"
            "    status: completed\n"
            "    outputs:\n"
            "      - outputs/stage7_geometry/geometry_graph_samples.pkl\n"
            "      - outputs/stage7_geometry/geometry_labels.csv\n"
            "      - outputs/stage7_geometry/geometry_dataset_summary.csv\n"
            "      - outputs/stage7_geometry/stage7_geometry_summary.md\n"
        )
        text = text.replace(marker, node + marker, 1)
    text = text.replace(
        "  - from: stage6b_egnn_diagnostics\n"
        "    to: stage7_ara_reproduction_report\n",
        "  - from: stage6b_egnn_diagnostics\n"
        "    to: stage7_geometry_sensitive_dataset\n"
        "  - from: stage7_geometry_sensitive_dataset\n"
        "    to: stage7_ara_reproduction_report\n",
        1,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def read_median_nn_by_image(path: Path) -> dict[str, float]:
    rows = read_csv(path)
    out = {}
    for row in rows:
        try:
            out[row["image_id"]] = float(row.get("median_nn_distance", "") or 1.0)
        except ValueError:
            out[row["image_id"]] = 1.0
    return out


def estimate_median_nn(sample: dict[str, Any]) -> float:
    coords = sample["coords"]
    distances = []
    for index, coord in enumerate(coords):
        nearest = math.inf
        for other_index, other in enumerate(coords):
            if index == other_index:
                continue
            nearest = min(nearest, math.hypot(float(coord[0]) - float(other[0]), float(coord[1]) - float(other[1])))
        if not math.isinf(nearest):
            distances.append(nearest)
    if not distances:
        return 1.0
    distances.sort()
    return distances[len(distances) // 2]


def draw_line(pixels: list[list[list[int]]], x0: int, y0: int, x1: int, y1: int, color: list[int]) -> None:
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        if 0 <= y < len(pixels) and 0 <= x < len(pixels[0]):
            pixels[y][x] = color[:]
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def paste_tile(sheet: list[list[list[int]]], tile: list[list[list[int]]], x0: int, y0: int) -> None:
    for y, row in enumerate(tile):
        for x, value in enumerate(row):
            sheet[y0 + y][x0 + x] = value[:]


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


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_text(path: Path, default_header: str, section: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else default_header
    path.write_text(existing + section, encoding="utf-8", newline="\n")


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage 7 geometry-sensitive synthetic labels")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    result = build_geometry_sensitive_labels(args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
