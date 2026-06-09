"""Train pure PyTorch EGNN-like models on Stage 5 synthetic graph labels."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage2_position_centers import write_rgb_png
from tem_graph_ara.stage6_egnn import (
    EGNNClassifier,
    classification_metrics,
    collate_graphs,
    move_batch_to_device,
)


ABLATION_COLUMNS = [
    "model_name",
    "use_coords",
    "test_accuracy",
    "test_macro_f1",
    "normal_f1",
    "point_defect_like_f1",
    "line_defect_like_f1",
    "n_train",
    "n_val",
    "n_test",
    "notes",
]


def train_from_config(config_path: str | Path, use_coords: bool) -> dict[str, Any]:
    config = load_config(config_path)
    set_seed(int(config.get("seed", 42)))
    class_names = list(config.get("labels", {}).get("class_names", ["normal", "point_defect_like", "line_defect_like"]))
    label_to_index = {label: index for index, label in enumerate(class_names)}
    samples = load_main_synthetic_samples(Path(config["inputs"]["synthetic_graph_samples_pkl"]))
    validate_parent_split_integrity(samples)
    split_samples = {
        split: [sample for sample in samples if sample.get("split") == split]
        for split in ("train", "val", "test")
    }
    train_samples = split_samples["train"]
    val_samples = split_samples["val"]
    test_samples = split_samples["test"]

    model_name = "egnn_with_coords" if use_coords else "egnn_without_coords"
    model_dir = Path(config["outputs"]["stage6_dir"]) / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_dir / "best_model.pt"
    train_log_csv = model_dir / "train_log.csv"
    metrics_json = model_dir / "metrics.json"
    confusion_matrix_png = model_dir / "confusion_matrix.png"

    training = config.get("training", {})
    device = torch.device(str(training.get("device", "cpu")))
    batch_size = int(training.get("batch_size", 32))
    train_loader = make_loader(train_samples, label_to_index, batch_size, shuffle=True, seed=int(config.get("seed", 42)))
    val_loader = make_loader(val_samples, label_to_index, batch_size, shuffle=False, seed=int(config.get("seed", 42)))
    test_loader = make_loader(test_samples, label_to_index, batch_size, shuffle=False, seed=int(config.get("seed", 42)))

    model_cfg = config.get("model", {})
    model = EGNNClassifier(
        input_dim=int(model_cfg.get("input_dim", 9)),
        hidden_dim=int(model_cfg.get("hidden_dim", 6)),
        n_layers=int(model_cfg.get("n_layers", 2)),
        num_classes=len(class_names),
        use_coords=use_coords,
    ).to(device)
    class_weights = compute_class_weights(train_samples, label_to_index).to(device)
    if torch.allclose(class_weights, torch.ones_like(class_weights)):
        class_weights_for_loss = None
        class_weight_note = "balanced_no_class_weights"
    else:
        class_weights_for_loss = class_weights
        class_weight_note = "class_weights_auto"
    criterion = nn.CrossEntropyLoss(weight=class_weights_for_loss)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-3)),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(training.get("scheduler_factor", 0.5)),
        patience=int(training.get("scheduler_patience", 8)),
    )

    max_epochs = int(training.get("max_epochs", 200))
    patience = int(training.get("early_stopping_patience", 20))
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    log_rows = []

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        train_eval = evaluate(model, train_loader, criterion, device, class_names)
        val_eval = evaluate(model, val_loader, criterion, device, class_names)
        scheduler.step(val_eval["macro_f1"])
        current_lr = optimizer.param_groups[0]["lr"]
        log_rows.append(
            {
                "epoch": str(epoch),
                "learning_rate": f"{current_lr:.8f}",
                "train_loss": f"{train_loss:.8f}",
                "train_macro_f1": f"{train_eval['macro_f1']:.8f}",
                "val_loss": f"{val_eval['loss']:.8f}",
                "val_macro_f1": f"{val_eval['macro_f1']:.8f}",
                "val_accuracy": f"{val_eval['accuracy']:.8f}",
            }
        )
        if val_eval["macro_f1"] > best_val_f1 + 1e-9:
            best_val_f1 = val_eval["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({"model_state_dict": model.state_dict(), "config": config, "use_coords": use_coords}, best_model_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

    final_metrics = {
        "train": evaluate(model, train_loader, criterion, device, class_names),
        "val": evaluate(model, val_loader, criterion, device, class_names),
        "test": evaluate(model, test_loader, criterion, device, class_names),
        "label_policy": {
            "dataset": "synthetic",
            "normal": "synthetic_assumed_normal_not_expert_ground_truth",
            "point_defect_like": "synthetic_intensity_depression_single_node",
            "line_defect_like": "synthetic_intensity_depression_collinear_nodes",
        },
        "model_name": model_name,
        "use_coords": use_coords,
        "best_epoch": best_epoch,
        "class_weight_note": class_weight_note,
        "n_train": len(train_samples),
        "n_val": len(val_samples),
        "n_test": len(test_samples),
    }
    _write_csv(train_log_csv, log_rows, ["epoch", "learning_rate", "train_loss", "train_macro_f1", "val_loss", "val_macro_f1", "val_accuracy"])
    metrics_json.write_text(json.dumps(make_json_safe(final_metrics), indent=2), encoding="utf-8")
    write_confusion_matrix_png(confusion_matrix_png, final_metrics["test"]["confusion_matrix"])
    update_ablation_summary(Path(config["outputs"]["ablation_summary_csv"]), final_metrics, class_names)
    write_training_curves_png(Path(config["outputs"]["training_curves_png"]), Path(config["outputs"]["stage6_dir"]))
    write_ablation_barplot_png(Path(config["outputs"]["ablation_barplot_png"]), Path(config["outputs"]["ablation_summary_csv"]))
    write_stage6_summary(Path(config["outputs"]["summary_md"]), config)
    append_ara_documents(config, final_metrics)

    return {
        "model_name": model_name,
        "use_coords": use_coords,
        "best_model_path": str(best_model_path),
        "train_log_csv": str(train_log_csv),
        "metrics_json": str(metrics_json),
        "confusion_matrix_png": str(confusion_matrix_png),
        "ablation_summary_csv": str(Path(config["outputs"]["ablation_summary_csv"])),
        "summary_md": str(Path(config["outputs"]["summary_md"])),
        "test_accuracy": final_metrics["test"]["accuracy"],
        "test_macro_f1": final_metrics["test"]["macro_f1"],
    }


def train_one_epoch(
    model: EGNNClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_graphs = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = criterion(logits, batch["labels"])
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * int(batch["n_graphs"])
        total_graphs += int(batch["n_graphs"])
    return total_loss / max(total_graphs, 1)


@torch.no_grad()
def evaluate(
    model: EGNNClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    label_sources: list[str] = []
    total_loss = 0.0
    total_graphs = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        logits = model(batch)
        loss = criterion(logits, batch["labels"])
        preds = logits.argmax(dim=1)
        y_true.extend(int(value) for value in batch["labels"].cpu().tolist())
        y_pred.extend(int(value) for value in preds.cpu().tolist())
        label_sources.extend(batch["label_sources"])
        total_loss += float(loss.item()) * int(batch["n_graphs"])
        total_graphs += int(batch["n_graphs"])
    metrics = classification_metrics(y_true, y_pred, class_names)
    metrics["loss"] = total_loss / max(total_graphs, 1)
    metrics["label_sources"] = sorted(set(label_sources))
    return metrics


def make_loader(
    samples: list[dict[str, Any]],
    label_to_index: dict[str, int],
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        samples,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        collate_fn=lambda batch: collate_graphs(list(batch), label_to_index),
    )


def load_main_synthetic_samples(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        samples = pickle.load(handle)
    return [sample for sample in samples if bool(sample.get("main_train_candidate", False))]


def validate_parent_split_integrity(samples: list[dict[str, Any]]) -> None:
    parent_to_split: dict[str, str] = {}
    for sample in samples:
        parent_id = str(sample.get("synthetic_parent_sample_id", ""))
        split = str(sample.get("split", ""))
        if parent_id in parent_to_split and parent_to_split[parent_id] != split:
            raise ValueError(f"parent_split_leak:{parent_id}")
        parent_to_split[parent_id] = split


def compute_class_weights(samples: list[dict[str, Any]], label_to_index: dict[str, int]) -> torch.Tensor:
    counts = Counter(sample["label"] for sample in samples)
    values = [counts.get(label, 0) for label in label_to_index]
    if len(set(values)) == 1:
        return torch.ones(len(label_to_index), dtype=torch.float32)
    total = sum(values)
    weights = [total / max(count, 1) / len(values) for count in values]
    return torch.tensor(weights, dtype=torch.float32)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def update_ablation_summary(path: Path, metrics: dict[str, Any], class_names: list[str]) -> None:
    rows = []
    if path.exists():
        rows = _read_csv(path)
        rows = [row for row in rows if row.get("model_name") != metrics["model_name"]]
    test = metrics["test"]
    per_class_f1 = test["per_class_f1"]
    rows.append(
        {
            "model_name": metrics["model_name"],
            "use_coords": str(metrics["use_coords"]).lower(),
            "test_accuracy": f"{test['accuracy']:.8f}",
            "test_macro_f1": f"{test['macro_f1']:.8f}",
            "normal_f1": f"{per_class_f1.get('normal', 0.0):.8f}",
            "point_defect_like_f1": f"{per_class_f1.get('point_defect_like', 0.0):.8f}",
            "line_defect_like_f1": f"{per_class_f1.get('line_defect_like', 0.0):.8f}",
            "n_train": str(metrics["n_train"]),
            "n_val": str(metrics["n_val"]),
            "n_test": str(metrics["n_test"]),
            "notes": "synthetic_labels_only_not_real_defect_ground_truth",
        }
    )
    rows = sorted(rows, key=lambda row: row["model_name"])
    _write_csv(path, rows, ABLATION_COLUMNS)


def write_confusion_matrix_png(path: Path, matrix: list[list[int]]) -> None:
    cell = 44
    pad = 10
    max_value = max([value for row in matrix for value in row] + [1])
    size = pad * 2 + cell * len(matrix)
    pixels = [[[250, 248, 240] for _ in range(size)] for _ in range(size)]
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            intensity = int(255 - 190 * (value / max_value))
            color = [intensity, intensity, 255]
            fill_rect(pixels, pad + x * cell, pad + y * cell, cell - 2, cell - 2, color)
    write_rgb_png(path, pixels, size, size)


def write_training_curves_png(path: Path, stage6_dir: Path) -> None:
    series = []
    for model_name in ("egnn_with_coords", "egnn_without_coords"):
        log_path = stage6_dir / model_name / "train_log.csv"
        if not log_path.exists():
            continue
        rows = _read_csv(log_path)
        series.append((model_name, rows))
    width, height = 640, 260
    pixels = [[[255, 255, 255] for _ in range(width)] for _ in range(height)]
    colors = {"egnn_with_coords": [20, 100, 220], "egnn_without_coords": [220, 100, 20]}
    for model_name, rows in series:
        values = [float(row["val_macro_f1"]) for row in rows]
        draw_line_series(pixels, values, colors[model_name], 30, 20, width - 40, height - 40, 0.0, 1.0)
    write_rgb_png(path, pixels, width, height)


def write_ablation_barplot_png(path: Path, summary_csv: Path) -> None:
    width, height = 420, 240
    pixels = [[[255, 255, 255] for _ in range(width)] for _ in range(height)]
    if summary_csv.exists():
        rows = _read_csv(summary_csv)
        bar_width = 70
        x = 80
        for row in rows:
            value = float(row.get("test_macro_f1", "0") or 0)
            bar_height = int(value * 170)
            color = [20, 100, 220] if row.get("use_coords") == "true" else [220, 100, 20]
            fill_rect(pixels, x, height - 30 - bar_height, bar_width, bar_height, color)
            x += 120
    write_rgb_png(path, pixels, width, height)


def draw_line_series(
    pixels: list[list[list[int]]],
    values: list[float],
    color: list[int],
    x0: int,
    y0: int,
    width: int,
    height: int,
    ymin: float,
    ymax: float,
) -> None:
    if len(values) < 2:
        return
    points = []
    for index, value in enumerate(values):
        x = x0 + int(index * width / max(1, len(values) - 1))
        y = y0 + height - int((value - ymin) / max(ymax - ymin, 1e-6) * height)
        points.append((x, y))
    for (xa, ya), (xb, yb) in zip(points, points[1:]):
        draw_line_pixels(pixels, xa, ya, xb, yb, color)


def draw_line_pixels(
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


def fill_rect(
    pixels: list[list[list[int]]],
    x0: int,
    y0: int,
    width: int,
    height: int,
    color: list[int],
) -> None:
    for y in range(max(0, y0), min(len(pixels), y0 + height)):
        for x in range(max(0, x0), min(len(pixels[0]), x0 + width)):
            pixels[y][x] = color[:]


def write_stage6_summary(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _read_csv(Path(config["outputs"]["ablation_summary_csv"])) if Path(config["outputs"]["ablation_summary_csv"]).exists() else []
    text = """# Stage 6 EGNN Synthetic Classification Summary

## Scope
This stage trains pure PyTorch EGNN-like graph classifiers on the Stage 5
synthetic classification dataset.

## Label Boundary
- The dataset is synthetic.
- normal is synthetic_assumed_normal, not expert-labeled normal.
- point_defect_like and line_defect_like are generated by feature depression.
- Metrics prove the EGNN pipeline can train, evaluate, and run coordinate
  ablation on synthetic labels.
- Metrics do not reproduce real vacancy / defect recognition performance.
- If with_coords and without_coords are similar, the likely cause is that the
  current synthetic task is mainly determined by 9D intensity features.
- Geometry-sensitive synthetic tasks or real expert labels are needed to test
  conclusions about spatial coordinate sensitivity.

## Ablation Results
| model_name | use_coords | test_accuracy | test_macro_f1 | normal_f1 | point_defect_like_f1 | line_defect_like_f1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
"""
    for row in rows:
        text += (
            f"| {row['model_name']} | {row['use_coords']} | {row['test_accuracy']} | "
            f"{row['test_macro_f1']} | {row['normal_f1']} | {row['point_defect_like_f1']} | "
            f"{row['line_defect_like_f1']} |\n"
        )
    text += f"""
## Outputs
- ablation_summary_csv: {config["outputs"]["ablation_summary_csv"]}
- training_curves_png: {config["outputs"]["training_curves_png"]}
- ablation_barplot_png: {config["outputs"]["ablation_barplot_png"]}

## Guardrails
This stage did not train ResNet and did not make real defect claims.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def append_ara_documents(config: dict[str, Any], metrics: dict[str, Any]) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section = f"""

## Stage 6 EGNN Synthetic Training - {timestamp}

### Goal
Train {metrics['model_name']} on Stage 5 synthetic graph classification labels.

### Results
- use_coords: {str(metrics['use_coords']).lower()}
- test_accuracy: {metrics['test']['accuracy']:.8f}
- test_macro_f1: {metrics['test']['macro_f1']:.8f}
- n_train: {metrics['n_train']}
- n_val: {metrics['n_val']}
- n_test: {metrics['n_test']}
- label_sources: {metrics['test']['label_sources']}

### Label Boundary
Metrics are for synthetic classification only. They are not real TEM defect or
vacancy performance claims.

### Guardrails
This stage did not run ResNet and did not claim original-paper real vacancy F1.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["egnn_defect_classification"]),
        "# egnn-defect-classification\n",
        f"""

## Stage 6 EGNN Synthetic Training
- Config: configs/stage6_egnn_train.yaml.
- Script: scripts/stage6_train_egnn.py.
- Model: {metrics['model_name']}.
- use_coords: {str(metrics['use_coords']).lower()}.
- Test accuracy: {metrics['test']['accuracy']:.8f}.
- Test macro F1: {metrics['test']['macro_f1']:.8f}.
- Metrics are synthetic-label engineering results only, not real defect
  ground-truth performance.
""",
    )
    write_claims(Path(ara["claims_path"]))
    update_task_graph(Path(ara["task_graph_path"]))


def write_claims(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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

## Cannot Claim
- Cannot claim these synthetic labels are real vacancy / defect ground truth.
- Cannot claim reproduction of the original paper's real defect-recognition
  performance.
- Cannot claim line_defect_like is equivalent to a real S vacancy line.
- Cannot claim synthetic label is a real TEM defect label.
- Cannot claim coordinate ablation results are equivalent to the original paper
  unless a later task is geometry-sensitive enough.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("version: 1\nproject: TEM-Graph-ARA-Repro\nstatus: stage6_egnn_training_complete\n", encoding="utf-8", newline="\n")
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("status: "):
            lines[index] = "status: stage6_egnn_training_complete"
            break
    text = "\n".join(lines) + "\n"
    text = text.replace(
        "  - id: stage6_egnn_defect_classification\n"
        "    title: EGNN and ResNet comparison experiments\n"
        "    status: pending",
        "  - id: stage6_egnn_defect_classification\n"
        "    title: EGNN synthetic classification ablation\n"
        "    status: completed\n"
        "    outputs:\n"
        "      - outputs/stage6/egnn_with_coords/best_model.pt\n"
        "      - outputs/stage6/egnn_with_coords/metrics.json\n"
        "      - outputs/stage6/egnn_without_coords/best_model.pt\n"
        "      - outputs/stage6/egnn_without_coords/metrics.json\n"
        "      - outputs/stage6/egnn_ablation_summary.csv\n"
        "      - outputs/stage6/stage6_summary.md",
        1,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: make_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return 0.0
    return value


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


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Stage 6 EGNN on synthetic labels")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    parser.add_argument("--use_coords", required=True, help="true or false")
    args = parser.parse_args(argv)
    result = train_from_config(args.config, parse_bool(args.use_coords))
    print(json.dumps(make_json_safe(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
