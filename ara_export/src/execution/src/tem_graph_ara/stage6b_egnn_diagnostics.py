"""Stage 6b diagnostics for EGNN synthetic classification results."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import pickle
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage2_position_centers import draw_filled_circle, write_rgb_png
from tem_graph_ara.stage3_corrected_delaunay_graphs import draw_line
from tem_graph_ara.stage6_egnn import EGNNClassifier, classification_metrics, collate_graphs, move_batch_to_device


PREDICTION_COLUMNS = [
    "model_name",
    "use_coords",
    "synthetic_sample_id",
    "synthetic_parent_sample_id",
    "image_id",
    "split",
    "true_label",
    "pred_label",
    "correct",
    "prob_normal",
    "prob_point_defect_like",
    "prob_line_defect_like",
    "n_nodes",
    "n_edges",
]

PER_IMAGE_COLUMNS = [
    "model_name",
    "use_coords",
    "image_id",
    "split",
    "n_samples",
    "accuracy",
    "macro_f1",
    "normal_f1",
    "point_defect_like_f1",
    "line_defect_like_f1",
    "n_normal",
    "n_point_defect_like",
    "n_line_defect_like",
]

SPLIT_COUNTS_COLUMNS = ["split", "label", "n_samples", "n_images", "image_ids"]

FEATURE_BY_LABEL_COLUMNS = [
    "split",
    "label",
    "mean_feature_value",
    "std_feature_value",
    "mean_center_node_feature",
    "mean_graph_feature_min",
    "mean_graph_feature_max",
]

FEATURE_BY_IMAGE_COLUMNS = [
    "image_id",
    "split",
    "label",
    "mean_feature_value",
    "std_feature_value",
    "mean_center_node_feature",
    "n_samples",
]


def run_stage6b_diagnostics(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    class_names = list(config.get("labels", {}).get("class_names", ["normal", "point_defect_like", "line_defect_like"]))
    samples = load_main_samples(Path(config["inputs"]["synthetic_graph_samples_pkl"]))
    label_to_index = {label: index for index, label in enumerate(class_names)}

    _ensure_output_dirs(config)
    with_predictions = load_or_infer_predictions(
        model_name="egnn_with_coords",
        use_coords=True,
        samples=samples,
        checkpoint_path=Path(config["inputs"]["with_coords_best_model_pt"]),
        output_csv=Path(config["outputs"]["with_coords_predictions_csv"]),
        class_names=class_names,
        label_to_index=label_to_index,
        device_name=str(config.get("diagnostics", {}).get("device", "cpu")),
    )
    without_predictions = load_or_infer_predictions(
        model_name="egnn_without_coords",
        use_coords=False,
        samples=samples,
        checkpoint_path=Path(config["inputs"]["without_coords_best_model_pt"]),
        output_csv=Path(config["outputs"]["without_coords_predictions_csv"]),
        class_names=class_names,
        label_to_index=label_to_index,
        device_name=str(config.get("diagnostics", {}).get("device", "cpu")),
    )

    all_predictions = with_predictions + without_predictions
    per_image_rows = build_per_image_metrics(all_predictions, class_names)
    split_label_rows = build_split_label_counts(samples)
    feature_by_label_rows = build_feature_distribution_by_label(samples)
    feature_by_image_rows = build_feature_distribution_by_image(samples)
    _write_csv(Path(config["outputs"]["per_image_metrics_csv"]), per_image_rows, PER_IMAGE_COLUMNS)
    _write_csv(Path(config["outputs"]["per_split_label_counts_csv"]), split_label_rows, SPLIT_COUNTS_COLUMNS)
    _write_csv(Path(config["outputs"]["feature_distribution_by_label_csv"]), feature_by_label_rows, FEATURE_BY_LABEL_COLUMNS)
    _write_csv(Path(config["outputs"]["feature_distribution_by_image_csv"]), feature_by_image_rows, FEATURE_BY_IMAGE_COLUMNS)

    failure_cases = [
        row
        for row in with_predictions
        if row["split"] == "test" and row["true_label"] == "normal" and row["correct"] == "false"
    ]
    sample_by_id = {sample["synthetic_sample_id"]: sample for sample in samples}
    selected_failures = failure_cases[: int(config.get("diagnostics", {}).get("max_failure_examples", 12))]
    png_status = write_failure_cases_png(
        Path(config["outputs"]["normal_failure_cases_png"]),
        selected_failures,
        sample_by_id,
    )
    write_failure_cases_html(
        Path(config["outputs"]["normal_failure_cases_html"]),
        selected_failures,
        config["outputs"]["normal_failure_cases_png"],
        png_status,
        len(failure_cases),
    )

    summary = build_diagnostic_summary(
        samples=samples,
        with_predictions=with_predictions,
        without_predictions=without_predictions,
        feature_by_image_rows=feature_by_image_rows,
        feature_by_label_rows=feature_by_label_rows,
        per_image_rows=per_image_rows,
        class_names=class_names,
    )
    write_report(Path(config["outputs"]["report_md"]), config, summary, png_status)
    append_ara_documents(config, summary)

    return {
        "with_coords_predictions_csv": str(Path(config["outputs"]["with_coords_predictions_csv"])),
        "without_coords_predictions_csv": str(Path(config["outputs"]["without_coords_predictions_csv"])),
        "per_image_metrics_csv": str(Path(config["outputs"]["per_image_metrics_csv"])),
        "normal_failure_cases_html": str(Path(config["outputs"]["normal_failure_cases_html"])),
        "normal_failure_cases_png": str(Path(config["outputs"]["normal_failure_cases_png"])) if png_status == "written" else "",
        "report_md": str(Path(config["outputs"]["report_md"])),
        "with_coords_test_normal_error_majority": summary["with_coords_test_normal_error_majority"],
        "without_coords_test_normal_error_majority": summary["without_coords_test_normal_error_majority"],
    }


def load_or_infer_predictions(
    *,
    model_name: str,
    use_coords: bool,
    samples: list[dict[str, Any]],
    checkpoint_path: Path,
    output_csv: Path,
    class_names: list[str],
    label_to_index: dict[str, int],
    device_name: str,
) -> list[dict[str, str]]:
    if output_csv.exists():
        return _read_csv(output_csv)
    rows = infer_predictions(
        model_name=model_name,
        use_coords=use_coords,
        samples=samples,
        checkpoint_path=checkpoint_path,
        class_names=class_names,
        label_to_index=label_to_index,
        device_name=device_name,
    )
    _write_csv(output_csv, rows, PREDICTION_COLUMNS)
    return rows


@torch.no_grad()
def infer_predictions(
    *,
    model_name: str,
    use_coords: bool,
    samples: list[dict[str, Any]],
    checkpoint_path: Path,
    class_names: list[str],
    label_to_index: dict[str, int],
    device_name: str,
) -> list[dict[str, str]]:
    device = torch.device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint.get("config", {}).get("model", {})
    model = EGNNClassifier(
        input_dim=int(model_config.get("input_dim", 9)),
        hidden_dim=int(model_config.get("hidden_dim", 6)),
        n_layers=int(model_config.get("n_layers", 2)),
        num_classes=len(class_names),
        use_coords=use_coords,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows: list[dict[str, str]] = []
    batch_size = 64
    for start in range(0, len(samples), batch_size):
        batch_samples = samples[start : start + batch_size]
        batch = collate_graphs(batch_samples, label_to_index)
        batch = move_batch_to_device(batch, device)
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).cpu().tolist()
        preds = [max(range(len(row)), key=lambda index: row[index]) for row in probs]
        for sample, pred_index, prob in zip(batch_samples, preds, probs):
            true_label = str(sample["label"])
            pred_label = class_names[pred_index]
            rows.append(
                {
                    "model_name": model_name,
                    "use_coords": str(use_coords).lower(),
                    "synthetic_sample_id": str(sample["synthetic_sample_id"]),
                    "synthetic_parent_sample_id": str(sample["synthetic_parent_sample_id"]),
                    "image_id": str(sample["image_id"]),
                    "split": str(sample["split"]),
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "correct": str(true_label == pred_label).lower(),
                    "prob_normal": f"{prob[0]:.8f}",
                    "prob_point_defect_like": f"{prob[1]:.8f}",
                    "prob_line_defect_like": f"{prob[2]:.8f}",
                    "n_nodes": str(len(sample["node_ids"])),
                    "n_edges": str(len(sample["edge_index"][0])),
                }
            )
    return rows


def build_per_image_metrics(predictions: list[dict[str, str]], class_names: list[str]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in predictions:
        groups[(row["model_name"], row["use_coords"], row["image_id"], row["split"])].append(row)
    out = []
    for (model_name, use_coords, image_id, split), rows in sorted(groups.items()):
        y_true = [class_names.index(row["true_label"]) for row in rows]
        y_pred = [class_names.index(row["pred_label"]) for row in rows]
        metrics = classification_metrics(y_true, y_pred, class_names)
        counts = Counter(row["true_label"] for row in rows)
        out.append(
            {
                "model_name": model_name,
                "use_coords": use_coords,
                "image_id": image_id,
                "split": split,
                "n_samples": str(len(rows)),
                "accuracy": f"{metrics['accuracy']:.8f}",
                "macro_f1": f"{metrics['macro_f1']:.8f}",
                "normal_f1": f"{metrics['per_class_f1'].get('normal', 0.0):.8f}",
                "point_defect_like_f1": f"{metrics['per_class_f1'].get('point_defect_like', 0.0):.8f}",
                "line_defect_like_f1": f"{metrics['per_class_f1'].get('line_defect_like', 0.0):.8f}",
                "n_normal": str(counts.get("normal", 0)),
                "n_point_defect_like": str(counts.get("point_defect_like", 0)),
                "n_line_defect_like": str(counts.get("line_defect_like", 0)),
            }
        )
    return out


def build_split_label_counts(samples: list[dict[str, Any]]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        groups[(str(sample["split"]), str(sample["label"]))].append(sample)
    rows = []
    for (split, label), group in sorted(groups.items()):
        image_ids = sorted({str(sample["image_id"]) for sample in group})
        rows.append(
            {
                "split": split,
                "label": label,
                "n_samples": str(len(group)),
                "n_images": str(len(image_ids)),
                "image_ids": "|".join(image_ids),
            }
        )
    return rows


def build_feature_distribution_by_label(samples: list[dict[str, Any]]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        groups[(str(sample["split"]), str(sample["label"]))].append(sample)
    rows = []
    for (split, label), group in sorted(groups.items()):
        stats = feature_stats(group)
        rows.append({"split": split, "label": label, **stats})
    return rows


def build_feature_distribution_by_image(samples: list[dict[str, Any]]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        groups[(str(sample["image_id"]), str(sample["split"]), str(sample["label"]))].append(sample)
    rows = []
    for (image_id, split, label), group in sorted(groups.items()):
        stats = feature_stats(group)
        rows.append(
            {
                "image_id": image_id,
                "split": split,
                "label": label,
                "mean_feature_value": stats["mean_feature_value"],
                "std_feature_value": stats["std_feature_value"],
                "mean_center_node_feature": stats["mean_center_node_feature"],
                "n_samples": str(len(group)),
            }
        )
    return rows


def feature_stats(samples: list[dict[str, Any]]) -> dict[str, str]:
    values = []
    center_values = []
    graph_mins = []
    graph_maxs = []
    for sample in samples:
        flat = [float(value) for row in sample["features"] for value in row]
        values.extend(flat)
        center = int(sample["center_node_local_index"])
        center_values.extend(float(value) for value in sample["features"][center])
        graph_mins.append(min(flat))
        graph_maxs.append(max(flat))
    return {
        "mean_feature_value": f"{mean(values):.8f}",
        "std_feature_value": f"{std(values):.8f}",
        "mean_center_node_feature": f"{mean(center_values):.8f}",
        "mean_graph_feature_min": f"{mean(graph_mins):.8f}",
        "mean_graph_feature_max": f"{mean(graph_maxs):.8f}",
    }


def build_diagnostic_summary(
    *,
    samples: list[dict[str, Any]],
    with_predictions: list[dict[str, str]],
    without_predictions: list[dict[str, str]],
    feature_by_image_rows: list[dict[str, str]],
    feature_by_label_rows: list[dict[str, str]],
    per_image_rows: list[dict[str, str]],
    class_names: list[str],
) -> dict[str, Any]:
    return {
        "test_image_ids": sorted({str(sample["image_id"]) for sample in samples if sample["split"] == "test"}),
        "train_image_ids": sorted({str(sample["image_id"]) for sample in samples if sample["split"] == "train"}),
        "val_image_ids": sorted({str(sample["image_id"]) for sample in samples if sample["split"] == "val"}),
        "with_coords_test_normal_error_majority": normal_error_majority(with_predictions),
        "without_coords_test_normal_error_majority": normal_error_majority(without_predictions),
        "with_coords_test_normal_error_counts": dict(normal_error_counts(with_predictions)),
        "without_coords_test_normal_error_counts": dict(normal_error_counts(without_predictions)),
        "feature_shift_summary": feature_shift_summary(feature_by_label_rows),
        "worst_test_images": worst_test_images(per_image_rows),
        "coordinate_gap_macro_f1": coordinate_gap_macro_f1(with_predictions, without_predictions, class_names),
    }


def normal_error_counts(predictions: list[dict[str, str]]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for row in predictions:
        if row["split"] == "test" and row["true_label"] == "normal" and row["correct"] == "false":
            counter[row["pred_label"]] += 1
    return counter


def normal_error_majority(predictions: list[dict[str, str]]) -> str:
    counts = normal_error_counts(predictions)
    if not counts:
        return "none"
    return counts.most_common(1)[0][0]


def feature_shift_summary(feature_by_label_rows: list[dict[str, str]]) -> dict[str, Any]:
    normal_rows = [row for row in feature_by_label_rows if row["label"] == "normal"]
    by_split = {row["split"]: float(row["mean_feature_value"]) for row in normal_rows}
    train = by_split.get("train")
    test = by_split.get("test")
    return {
        "normal_train_mean_feature": train,
        "normal_test_mean_feature": test,
        "normal_test_minus_train": None if train is None or test is None else test - train,
    }


def worst_test_images(per_image_rows: list[dict[str, str]]) -> list[str]:
    rows = [row for row in per_image_rows if row["split"] == "test"]
    rows = sorted(rows, key=lambda row: (float(row["normal_f1"]), float(row["macro_f1"]), row["image_id"]))
    return [row["image_id"] for row in rows[:5]]


def coordinate_gap_macro_f1(
    with_predictions: list[dict[str, str]],
    without_predictions: list[dict[str, str]],
    class_names: list[str],
) -> float:
    def test_macro(predictions: list[dict[str, str]]) -> float:
        rows = [row for row in predictions if row["split"] == "test"]
        metrics = classification_metrics(
            [class_names.index(row["true_label"]) for row in rows],
            [class_names.index(row["pred_label"]) for row in rows],
            class_names,
        )
        return float(metrics["macro_f1"])

    return test_macro(with_predictions) - test_macro(without_predictions)


def write_failure_cases_png(
    path: Path,
    failures: list[dict[str, str]],
    sample_by_id: dict[str, dict[str, Any]],
) -> str:
    if not failures:
        return "no_failures"
    tiles = [render_failure_tile(sample_by_id[row["synthetic_sample_id"]], row) for row in failures if row["synthetic_sample_id"] in sample_by_id]
    if not tiles:
        return "no_renderable_failures"
    cols = min(4, len(tiles))
    tile_width = max(len(tile[0]) for tile in tiles)
    tile_height = max(len(tile) for tile in tiles)
    rows = math.ceil(len(tiles) / cols)
    sheet = [[[245, 245, 245] for _ in range(cols * tile_width)] for _ in range(rows * tile_height)]
    for index, tile in enumerate(tiles):
        paste_tile(sheet, tile, (index % cols) * tile_width, (index // cols) * tile_height)
    write_rgb_png(path, sheet, len(sheet[0]), len(sheet))
    return "written"


def render_failure_tile(sample: dict[str, Any], row: dict[str, str]) -> list[list[list[int]]]:
    scale = 26
    pad = 20
    size = 160
    tile = [[[255, 255, 255] for _ in range(size)] for _ in range(size)]
    coords = sample["rel_coords"]
    xs = [float(coord[0]) for coord in coords]
    ys = [float(coord[1]) for coord in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1e-6)

    def project(index: int) -> tuple[int, int]:
        x = int(pad + (float(coords[index][0]) - min_x) / span * (size - 2 * pad))
        y = int(pad + (float(coords[index][1]) - min_y) / span * (size - 2 * pad))
        return x, y

    for src, dst in zip(sample["edge_index"][0], sample["edge_index"][1]):
        if 0 <= src < len(coords) and 0 <= dst < len(coords):
            x0, y0 = project(src)
            x1, y1 = project(dst)
            draw_line(tile, x0, y0, x1, y1, [0, 96, 255])
    center = int(sample["center_node_local_index"])
    for index in range(len(coords)):
        x, y = project(index)
        color = [255, 220, 0] if index == center else [255, 0, 0]
        draw_filled_circle(tile, x, y, 3.0, color)
    return tile


def write_failure_cases_html(
    path: Path,
    failures: list[dict[str, str]],
    png_path: str,
    png_status: str,
    total_failure_count: int,
) -> None:
    rows = []
    for row in failures:
        rows.append(
            "<tr>"
            f"<td>{html.escape(row['synthetic_sample_id'])}</td>"
            f"<td>{html.escape(row['image_id'])}</td>"
            f"<td>{html.escape(row['true_label'])}</td>"
            f"<td>{html.escape(row['pred_label'])}</td>"
            f"<td>{row['prob_normal']}</td>"
            f"<td>{row['prob_point_defect_like']}</td>"
            f"<td>{row['prob_line_defect_like']}</td>"
            "</tr>"
        )
    image_html = f"<img src=\"{Path(png_path).name}\" alt=\"normal failure cases\">" if png_status == "written" else ""
    note = "All selected examples are test split true normal prediction failures."
    if total_failure_count > 0 and total_failure_count == len(failures):
        note += " Displayed all available failures."
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Stage 6b Normal Failure Cases</title>
<style>
body {{ font-family: Georgia, serif; margin: 24px; background: #f4efe5; color: #17140f; }}
img {{ max-width: 100%; border: 1px solid #b8aa91; }}
table {{ border-collapse: collapse; margin-top: 18px; font-size: 13px; }}
th, td {{ border: 1px solid #c9bda8; padding: 6px 8px; }}
th {{ background: #efe3cf; }}
</style></head>
<body>
<h1>Stage 6b Normal Failure Cases</h1>
<p>{html.escape(note)}</p>
<p>Total test normal failures: {total_failure_count}. PNG status: {html.escape(png_status)}</p>
{image_html}
<table>
<thead><tr><th>synthetic_sample_id</th><th>image_id</th><th>true_label</th><th>pred_label</th><th>prob_normal</th><th>prob_point</th><th>prob_line</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table>
</body></html>
""",
        encoding="utf-8",
        newline="\n",
    )


def write_report(path: Path, config: dict[str, Any], summary: dict[str, Any], png_status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shift = summary["feature_shift_summary"]
    text = f"""# Stage 6b EGNN Result Diagnostic Report

## Scope
This stage analyzes existing Stage 5 synthetic data and Stage 6 EGNN outputs.
It does not train new models, modify Stage 5 data, or run ResNet.

## Engineering Status
Stage 6 completed the engineering training loop: synthetic graph classification
models were trained, evaluated, and compared with/without coordinates.

## Why These Are Not Real Defect Metrics
Labels are synthetic. normal means synthetic_assumed_normal, and point/line
defect-like classes are produced by feature intensity depression. The metrics
cannot be interpreted as real TEM defect or vacancy recognition performance.

## normal_f1=0 Diagnosis
- with_coords test normal errors mostly predicted as: {summary['with_coords_test_normal_error_majority']}
- without_coords test normal errors mostly predicted as: {summary['without_coords_test_normal_error_majority']}
- with_coords error counts: {summary['with_coords_test_normal_error_counts']}
- without_coords error counts: {summary['without_coords_test_normal_error_counts']}
- normal_f1=0 is most consistent with test normal samples being mapped into the
  point_defect_like decision region, not with successful normal recognition.

## Split and Image Distribution
- train image_ids: {', '.join(summary['train_image_ids'])}
- val image_ids: {', '.join(summary['val_image_ids'])}
- test image_ids: {', '.join(summary['test_image_ids'])}
- worst test image_ids by normal_f1 / macro_f1: {', '.join(summary['worst_test_images'])}

## Feature Distribution Shift
- normal train mean feature: {shift.get('normal_train_mean_feature')}
- normal test mean feature: {shift.get('normal_test_mean_feature')}
- normal test minus train: {shift.get('normal_test_minus_train')}
- A large train/test shift means the current image-level split is exposing
  image-domain variation that the simple synthetic labels do not control.

## Coordinate Ablation Interpretation
- with-minus-without test macro F1 gap: {summary['coordinate_gap_macro_f1']:.8f}
- The small gap is expected because current synthetic labels are generated
  mainly by 9D intensity feature depression. Geometry is not the dominant label
  mechanism, so this task is not geometry-sensitive enough to validate the
  original paper's coordinate conclusions.

## Synthetic Dataset Defects
- The synthetic normal class is assumed normal, not expert normal.
- The point/line labels are created by feature scaling, not physical defects.
- The image-level split creates domain shift across image_id.
- The test split can have normal feature distributions that are closer to
  point_defect_like than train normal samples.

## Recommendations
- Do not interpret Stage 6 as reliable normal / defect recognition.
- ResNet baseline is useful, but the first priority should be a
  geometry-sensitive synthetic task if the next question is coordinate ablation.
- If the next question is model comparison on the same flawed synthetic labels,
  run ResNet patch baseline with the same split and document the same caveats.
- For paper-like claims, collect real defect images and expert/manual labels.

## Outputs
- with_coords predictions: {config['outputs']['with_coords_predictions_csv']}
- without_coords predictions: {config['outputs']['without_coords_predictions_csv']}
- per_image_metrics: {config['outputs']['per_image_metrics_csv']}
- feature_by_label: {config['outputs']['feature_distribution_by_label_csv']}
- normal_failure_cases_html: {config['outputs']['normal_failure_cases_html']}
- normal_failure_cases_png_status: {png_status}
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def append_ara_documents(config: dict[str, Any], summary: dict[str, Any]) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section = f"""

## Stage 6b EGNN Diagnostics - {timestamp}

### Goal
Diagnose existing EGNN synthetic classification results without retraining.

### Results
- with_coords_test_normal_errors_mostly_predicted_as: {summary['with_coords_test_normal_error_majority']}
- without_coords_test_normal_errors_mostly_predicted_as: {summary['without_coords_test_normal_error_majority']}
- test_image_ids: {', '.join(summary['test_image_ids'])}
- coordinate_gap_macro_f1: {summary['coordinate_gap_macro_f1']:.8f}

### Interpretation
The current synthetic dataset has cross-image generalization issues. test
normal_f1=0 indicates normal samples are not reliably recognized on the test
images. This is a synthetic pipeline failure mode, not a real defect metric.

### Guardrails
No new model training, ResNet baseline, or Stage 5 data modification was done.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["egnn_defect_classification"]),
        "# egnn-defect-classification\n",
        f"""

## Stage 6b EGNN Diagnostics
- Config: configs/stage6b_egnn_diagnostics.yaml.
- Script: scripts/stage6b_diagnose_egnn_results.py.
- No new training was performed.
- normal_f1=0 is diagnosed as test normal samples being mostly predicted as
  {summary['with_coords_test_normal_error_majority']} for the with-coordinate
  model.
- Current coordinate ablation is not decisive because labels are dominated by
  feature intensity depression rather than geometry.
""",
    )
    write_claims(Path(ara["claims_path"]))
    update_task_graph(Path(ara["task_graph_path"]))


def write_claims(path: Path) -> None:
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
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("version: 1\nproject: TEM-Graph-ARA-Repro\nstatus: stage6b_egnn_diagnostics_complete\n", encoding="utf-8", newline="\n")
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("status: "):
            lines[index] = "status: stage6b_egnn_diagnostics_complete"
            break
    text = "\n".join(lines) + "\n"
    if "id: stage6b_egnn_diagnostics" not in text:
        marker = "  - id: stage7_ara_reproduction_report\n"
        node = (
            "  - id: stage6b_egnn_diagnostics\n"
            "    title: EGNN result diagnostics and synthetic dataset error analysis\n"
            "    status: completed\n"
            "    outputs:\n"
            "      - outputs/stage6b/egnn_with_coords_predictions.csv\n"
            "      - outputs/stage6b/egnn_without_coords_predictions.csv\n"
            "      - outputs/stage6b/per_image_metrics.csv\n"
            "      - outputs/stage6b/stage6b_diagnostic_report.md\n"
        )
        text = text.replace(marker, node + marker, 1)
    text = text.replace(
        "  - from: stage6_egnn_defect_classification\n"
        "    to: stage7_ara_reproduction_report\n",
        "  - from: stage6_egnn_defect_classification\n"
        "    to: stage6b_egnn_diagnostics\n"
        "  - from: stage6b_egnn_diagnostics\n"
        "    to: stage7_ara_reproduction_report\n",
        1,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def load_main_samples(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        samples = pickle.load(handle)
    return [sample for sample in samples if bool(sample.get("main_train_candidate", False))]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if not values:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / len(values))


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


def _read_csv(path: Path) -> list[dict[str, str]]:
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


def _append_text(path: Path, default_header: str, section: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else default_header
    path.write_text(existing + section, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose Stage 6 EGNN synthetic results")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    result = run_stage6b_diagnostics(args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
