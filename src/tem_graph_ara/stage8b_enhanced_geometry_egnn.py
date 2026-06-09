"""Enhanced EGNN diagnostic for Stage 8b geometry-sensitive labels."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage2_position_centers import write_rgb_png
from tem_graph_ara.stage6_egnn import graph_mean_pool
from tem_graph_ara.stage6_train_egnn import (
    compute_class_weights,
    evaluate,
    make_json_safe,
    make_loader,
    set_seed,
    train_one_epoch,
    write_confusion_matrix_png,
)
from tem_graph_ara.stage8_geometry_train_egnn import load_main_geometry_samples, validate_geometry_parent_split_integrity
from tem_graph_ara.stage8b_geometry_diagnostics import (
    append_stage8b_claims,
    append_text,
    fill_rect,
    read_csv,
    update_task_graph,
    write_final_report,
)


ENHANCED_ABLATION_COLUMNS = [
    "model_name",
    "use_coords",
    "test_accuracy",
    "test_macro_f1",
    "geometry_normal_f1",
    "point_distortion_like_f1",
    "line_distortion_like_f1",
    "n_train",
    "n_val",
    "n_test",
    "notes",
]


class EnhancedEGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, use_coords: bool) -> None:
        super().__init__()
        self.use_coords = use_coords
        edge_input_dim = hidden_dim * 2 + (8 if use_coords else 0)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, rel_coords: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.shape[1] == 0:
            aggregated = torch.zeros_like(h)
        else:
            src = edge_index[0]
            dst = edge_index[1]
            edge_parts = [h[src], h[dst]]
            if self.use_coords:
                delta = rel_coords[src] - rel_coords[dst]
                squared_distance = (delta**2).sum(dim=1, keepdim=True)
                distance = torch.sqrt(squared_distance.clamp_min(1e-12))
                edge_parts.extend([delta, distance, squared_distance, rel_coords[src], rel_coords[dst]])
            messages = self.edge_mlp(torch.cat(edge_parts, dim=1))
            aggregated = torch.zeros_like(h)
            aggregated.index_add_(0, dst, messages)
        update = self.node_mlp(torch.cat([h, aggregated], dim=1))
        return self.norm(h + update)


class EnhancedEGNNClassifier(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        n_layers: int,
        num_classes: int,
        use_coords: bool,
    ) -> None:
        super().__init__()
        self.use_coords = use_coords
        node_input_dim = input_dim + (3 if use_coords else 0)
        self.input_proj = nn.Sequential(nn.Linear(node_input_dim, hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList(EnhancedEGNNLayer(hidden_dim, use_coords) for _ in range(n_layers))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        node_input = batch["node_features"]
        rel_coords = batch["rel_coords"]
        if self.use_coords:
            distance_to_center = torch.sqrt((rel_coords**2).sum(dim=1, keepdim=True).clamp_min(1e-12))
            node_input = torch.cat([node_input, rel_coords, distance_to_center], dim=1)
        h = self.input_proj(node_input)
        for layer in self.layers:
            h = layer(h, rel_coords, batch["edge_index"])
        mean_pooled = graph_mean_pool(h, batch["graph_batch_index"], int(batch["n_graphs"]))
        max_pooled = graph_max_pool(h, batch["graph_batch_index"], int(batch["n_graphs"]))
        return self.classifier(torch.cat([mean_pooled, max_pooled], dim=1))


def graph_max_pool(h: torch.Tensor, graph_batch_index: torch.Tensor, n_graphs: int) -> torch.Tensor:
    pooled = []
    for graph_index in range(n_graphs):
        mask = graph_batch_index == graph_index
        if bool(mask.any()):
            pooled.append(h[mask].max(dim=0).values)
        else:
            pooled.append(torch.zeros(h.shape[1], dtype=h.dtype, device=h.device))
    return torch.stack(pooled, dim=0)


def train_enhanced_from_config(config_path: str | Path, use_coords: bool) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    class_names = list(
        config.get("labels", {}).get(
            "class_names",
            ["geometry_normal", "point_distortion_like", "line_distortion_like"],
        )
    )
    label_to_index = {label: index for index, label in enumerate(class_names)}
    samples = load_main_geometry_samples(Path(config["inputs"]["geometry_graph_samples_pkl"]))
    validate_geometry_parent_split_integrity(samples)
    split_samples = {
        split: [sample for sample in samples if sample.get("split") == split]
        for split in ("train", "val", "test")
    }
    train_samples = split_samples["train"]
    val_samples = split_samples["val"]
    test_samples = split_samples["test"]

    model_name = "enhanced_egnn_with_coords" if use_coords else "enhanced_egnn_without_coords"
    model_dir = Path(config["outputs"]["stage8b_dir"]) / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_dir / "best_model.pt"
    train_log_csv = model_dir / "train_log.csv"
    metrics_json = model_dir / "metrics.json"
    confusion_matrix_png = model_dir / "confusion_matrix.png"

    training = config.get("training", {})
    device = torch.device(str(training.get("device", "cpu")))
    batch_size = int(training.get("batch_size", 32))
    train_loader = make_loader(train_samples, label_to_index, batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_samples, label_to_index, batch_size, shuffle=False, seed=seed)
    test_loader = make_loader(test_samples, label_to_index, batch_size, shuffle=False, seed=seed)

    model_cfg = config.get("model", {})
    model = EnhancedEGNNClassifier(
        input_dim=int(model_cfg.get("input_dim", 9)),
        hidden_dim=int(model_cfg.get("hidden_dim", 64)),
        n_layers=int(model_cfg.get("n_layers", 3)),
        num_classes=len(class_names),
        use_coords=use_coords,
    ).to(device)
    class_weights = compute_class_weights(train_samples, label_to_index).to(device)
    criterion = nn.CrossEntropyLoss(weight=None if torch.allclose(class_weights, torch.ones_like(class_weights)) else class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-3)),
        weight_decay=float(training.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(training.get("scheduler_factor", 0.5)),
        patience=int(training.get("scheduler_patience", 10)),
    )
    max_epochs = int(training.get("max_epochs", 200))
    patience = int(training.get("early_stopping_patience", 30))
    best_val_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    log_rows = []

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        train_eval = evaluate(model, train_loader, criterion, device, class_names)
        val_eval = evaluate(model, val_loader, criterion, device, class_names)
        scheduler.step(val_eval["macro_f1"])
        log_rows.append(
            {
                "epoch": str(epoch),
                "learning_rate": f"{optimizer.param_groups[0]['lr']:.8f}",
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
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "use_coords": use_coords,
                    "class_names": class_names,
                    "dataset": "stage8b_geometry_sensitive_synthetic",
                },
                best_model_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

    final_metrics = {
        "train": evaluate(model, train_loader, criterion, device, class_names),
        "val": evaluate(model, val_loader, criterion, device, class_names),
        "test": evaluate(model, test_loader, criterion, device, class_names),
        "label_policy": {
            "dataset": "geometry_sensitive_synthetic_stage8b",
            "geometry_normal": "synthetic_geometry_original_not_expert_ground_truth",
            "point_distortion_like": "synthetic_single_node_coordinate_displacement",
            "line_distortion_like": "synthetic_collinear_node_coordinate_distortion",
        },
        "model_name": model_name,
        "use_coords": use_coords,
        "best_epoch": best_epoch,
        "n_train": len(train_samples),
        "n_val": len(val_samples),
        "n_test": len(test_samples),
    }
    write_csv(
        train_log_csv,
        log_rows,
        ["epoch", "learning_rate", "train_loss", "train_macro_f1", "val_loss", "val_macro_f1", "val_accuracy"],
    )
    metrics_json.write_text(json.dumps(make_json_safe(final_metrics), indent=2), encoding="utf-8")
    write_confusion_matrix_png(confusion_matrix_png, final_metrics["test"]["confusion_matrix"])
    update_enhanced_ablation_summary(Path(config["outputs"]["enhanced_ablation_summary_csv"]), final_metrics)
    write_enhanced_training_curves_png(Path(config["outputs"]["enhanced_training_curves_png"]), Path(config["outputs"]["stage8b_dir"]))
    write_enhanced_ablation_barplot_png(
        Path(config["outputs"]["enhanced_ablation_barplot_png"]),
        Path(config["outputs"]["enhanced_ablation_summary_csv"]),
    )
    write_final_report(Path(config["outputs"]["final_diagnostic_report_md"]), config)
    append_ara_documents(config, final_metrics)

    return {
        "model_name": model_name,
        "use_coords": use_coords,
        "best_model_path": str(best_model_path),
        "train_log_csv": str(train_log_csv),
        "metrics_json": str(metrics_json),
        "confusion_matrix_png": str(confusion_matrix_png),
        "ablation_summary_csv": str(Path(config["outputs"]["enhanced_ablation_summary_csv"])),
        "final_diagnostic_report_md": str(Path(config["outputs"]["final_diagnostic_report_md"])),
        "test_accuracy": final_metrics["test"]["accuracy"],
        "test_macro_f1": final_metrics["test"]["macro_f1"],
    }


def update_enhanced_ablation_summary(path: Path, metrics: dict[str, Any]) -> None:
    rows = read_csv(path)
    rows = [row for row in rows if row.get("model_name") != metrics["model_name"]]
    test = metrics["test"]
    per_f1 = test["per_class_f1"]
    notes = [
        "stage8b_enhanced_geometry_synthetic_only_not_real_defect",
        "with_coords_uses_explicit_dx_dy_distance_rel_coords" if metrics["use_coords"] else "without_coords_uses_features_and_edge_index_only",
    ]
    rows.append(
        {
            "model_name": metrics["model_name"],
            "use_coords": str(metrics["use_coords"]).lower(),
            "test_accuracy": f"{test['accuracy']:.8f}",
            "test_macro_f1": f"{test['macro_f1']:.8f}",
            "geometry_normal_f1": f"{per_f1.get('geometry_normal', 0.0):.8f}",
            "point_distortion_like_f1": f"{per_f1.get('point_distortion_like', 0.0):.8f}",
            "line_distortion_like_f1": f"{per_f1.get('line_distortion_like', 0.0):.8f}",
            "n_train": str(metrics["n_train"]),
            "n_val": str(metrics["n_val"]),
            "n_test": str(metrics["n_test"]),
            "notes": "; ".join(notes),
        }
    )
    rows = sorted(rows, key=lambda row: row["model_name"])
    write_csv(path, rows, ENHANCED_ABLATION_COLUMNS)


def write_enhanced_training_curves_png(path: Path, stage8b_dir: Path) -> None:
    width, height = 640, 260
    pixels = [[[255, 255, 255] for _ in range(width)] for _ in range(height)]
    colors = {"enhanced_egnn_with_coords": [20, 100, 220], "enhanced_egnn_without_coords": [220, 100, 20]}
    for model_name, color in colors.items():
        log_path = stage8b_dir / model_name / "train_log.csv"
        if not log_path.exists():
            continue
        rows = read_csv(log_path)
        values = [float(row["val_macro_f1"]) for row in rows]
        draw_line_series(pixels, values, color, 30, 20, width - 45, height - 45, 0.0, 1.0)
    write_rgb_png(path, pixels, width, height)


def write_enhanced_ablation_barplot_png(path: Path, summary_csv: Path) -> None:
    width, height = 420, 240
    pixels = [[[255, 255, 255] for _ in range(width)] for _ in range(height)]
    rows = read_csv(summary_csv)
    x = 80
    for row in rows:
        value = float(row.get("test_macro_f1", "0") or 0)
        bar_h = int(value * 170)
        color = [20, 100, 220] if row.get("use_coords") == "true" else [220, 100, 20]
        fill_rect(pixels, x, height - 30 - bar_h, 70, bar_h, color)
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


def draw_line_pixels(pixels: list[list[list[int]]], x0: int, y0: int, x1: int, y1: int, color: list[int]) -> None:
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


def append_ara_documents(config: dict[str, Any], metrics: dict[str, Any]) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section = f"""

## Stage 8b Enhanced Geometry EGNN - {timestamp}

### Goal
Train {metrics['model_name']} as a Stage 8b diagnostic of coordinate injection
strength.

### Results
- use_coords: {str(metrics['use_coords']).lower()}
- test_accuracy: {metrics['test']['accuracy']:.8f}
- test_macro_f1: {metrics['test']['macro_f1']:.8f}
- n_train: {metrics['n_train']}
- n_val: {metrics['n_val']}
- n_test: {metrics['n_test']}

### Guardrails
This is a synthetic geometry diagnostic only. It is not a ResNet baseline and
does not claim real defect/vacancy performance.
"""
    append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    append_text(
        Path(ara["skills"]["egnn_defect_classification"]),
        "# egnn-defect-classification\n",
        f"""

## Stage 8b Enhanced Geometry EGNN
- Config: configs/stage8b_geometry_diagnostics.yaml.
- Script: scripts/stage8b_train_enhanced_geometry_egnn.py.
- Model: {metrics['model_name']}.
- use_coords: {str(metrics['use_coords']).lower()}.
- Test accuracy: {metrics['test']['accuracy']:.8f}.
- Test macro F1: {metrics['test']['macro_f1']:.8f}.
- with_coords explicitly uses dx, dy, distance, squared_distance, and rel_coords;
  without_coords uses only 9D features and edge_index.
""",
    )
    append_stage8b_claims(Path(ara["claims_path"]))
    update_task_graph(Path(ara["task_graph_path"]))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Stage 8b enhanced geometry EGNN")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    parser.add_argument("--use_coords", required=True, help="true or false")
    args = parser.parse_args(argv)
    result = train_enhanced_from_config(args.config, parse_bool(args.use_coords))
    print(json.dumps(make_json_safe(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
