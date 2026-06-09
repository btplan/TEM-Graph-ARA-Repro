"""Train EGNN-like models on Stage 7 geometry-sensitive synthetic labels."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage6_egnn import EGNNClassifier
from tem_graph_ara.stage6_train_egnn import (
    compute_class_weights,
    evaluate,
    make_json_safe,
    make_loader,
    set_seed,
    train_one_epoch,
    write_ablation_barplot_png,
    write_confusion_matrix_png,
    write_training_curves_png,
)


GEOMETRY_ABLATION_COLUMNS = [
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


def train_geometry_from_config(config_path: str | Path, use_coords: bool) -> dict[str, Any]:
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
    dataset_checks = diagnose_geometry_dataset(samples, class_names)

    split_samples = {
        split: [sample for sample in samples if sample.get("split") == split]
        for split in ("train", "val", "test")
    }
    train_samples = split_samples["train"]
    val_samples = split_samples["val"]
    test_samples = split_samples["test"]

    model_name = "egnn_with_coords" if use_coords else "egnn_without_coords"
    stage8_dir = Path(config["outputs"]["stage8_dir"])
    model_dir = stage8_dir / model_name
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
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "use_coords": use_coords,
                    "class_names": class_names,
                    "dataset": "stage7_geometry_sensitive_synthetic",
                },
                best_model_path,
            )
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
            "dataset": "geometry_sensitive_synthetic",
            "geometry_normal": "synthetic_geometry_original_not_expert_ground_truth",
            "point_distortion_like": "synthetic_single_node_coordinate_displacement",
            "line_distortion_like": "synthetic_collinear_node_coordinate_distortion",
        },
        "dataset_checks": dataset_checks,
        "model_name": model_name,
        "use_coords": use_coords,
        "best_epoch": best_epoch,
        "class_weight_note": class_weight_note,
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
    update_geometry_ablation_summary(Path(config["outputs"]["ablation_summary_csv"]), final_metrics, class_names)
    write_training_curves_png(Path(config["outputs"]["training_curves_png"]), stage8_dir)
    write_ablation_barplot_png(Path(config["outputs"]["ablation_barplot_png"]), Path(config["outputs"]["ablation_summary_csv"]))
    write_stage8_summary(Path(config["outputs"]["summary_md"]), config, samples, dataset_checks)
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


def load_main_geometry_samples(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        samples = pickle.load(handle)
    return [sample for sample in samples if bool(sample.get("main_train_candidate", False))]


def validate_geometry_parent_split_integrity(samples: list[dict[str, Any]]) -> None:
    parent_to_split: dict[str, str] = {}
    for sample in samples:
        parent_id = str(sample.get("geometry_parent_sample_id", ""))
        split = str(sample.get("split", ""))
        if parent_id in parent_to_split and parent_to_split[parent_id] != split:
            raise ValueError(f"geometry_parent_split_leak:{parent_id}")
        parent_to_split[parent_id] = split


def diagnose_geometry_dataset(samples: list[dict[str, Any]], class_names: list[str]) -> dict[str, Any]:
    by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        by_parent[str(sample.get("geometry_parent_sample_id", ""))].append(sample)
    feature_unchanged = True
    edge_unchanged = True
    node_edge_leakage_possible = False
    parent_label_counts = []
    for parent_id, variants in by_parent.items():
        features0 = json.dumps(variants[0].get("features", []), sort_keys=True)
        edges0 = json.dumps(variants[0].get("edge_index", []), sort_keys=True)
        node_edge_pairs = set()
        labels = set()
        for variant in variants:
            feature_unchanged = feature_unchanged and json.dumps(variant.get("features", []), sort_keys=True) == features0
            edge_unchanged = edge_unchanged and json.dumps(variant.get("edge_index", []), sort_keys=True) == edges0
            node_edge_pairs.add((len(variant.get("node_ids", [])), len(variant.get("edge_index", [[], []])[0])))
            labels.add(str(variant.get("label", "")))
        if len(node_edge_pairs) > 1:
            node_edge_leakage_possible = True
        parent_label_counts.append(len(labels))
    label_counts = Counter(sample["label"] for sample in samples)
    split_counts = Counter(sample.get("split", "") for sample in samples)
    missing_labels = [label for label in class_names if label_counts.get(label, 0) == 0]
    return {
        "n_samples": len(samples),
        "n_parents": len(by_parent),
        "label_counts": dict(label_counts),
        "split_counts": dict(split_counts),
        "feature_unchanged_check_pass": feature_unchanged,
        "edge_index_unchanged_check_pass": edge_unchanged,
        "node_edge_leakage_possible": node_edge_leakage_possible,
        "missing_labels": missing_labels,
        "min_variants_per_parent": min(parent_label_counts) if parent_label_counts else 0,
    }


def update_geometry_ablation_summary(path: Path, metrics: dict[str, Any], class_names: list[str]) -> None:
    rows = []
    if path.exists():
        rows = read_csv(path)
        rows = [row for row in rows if row.get("model_name") != metrics["model_name"]]
    test = metrics["test"]
    per_class_f1 = test["per_class_f1"]
    notes = [
        "geometry_sensitive_synthetic_only_not_real_defect_ground_truth",
        "without_coords_uses_edge_index_topology_but_not_rel_coords_or_squared_distance",
    ]
    if not metrics["use_coords"] and test["macro_f1"] >= 0.80:
        notes.append("high_without_coords_check_topology_leakage_task_ease_feature_or_parent_leakage")
    rows.append(
        {
            "model_name": metrics["model_name"],
            "use_coords": str(metrics["use_coords"]).lower(),
            "test_accuracy": f"{test['accuracy']:.8f}",
            "test_macro_f1": f"{test['macro_f1']:.8f}",
            "geometry_normal_f1": f"{per_class_f1.get('geometry_normal', 0.0):.8f}",
            "point_distortion_like_f1": f"{per_class_f1.get('point_distortion_like', 0.0):.8f}",
            "line_distortion_like_f1": f"{per_class_f1.get('line_distortion_like', 0.0):.8f}",
            "n_train": str(metrics["n_train"]),
            "n_val": str(metrics["n_val"]),
            "n_test": str(metrics["n_test"]),
            "notes": "; ".join(notes),
        }
    )
    rows = sorted(rows, key=lambda row: row["model_name"])
    write_csv(path, rows, GEOMETRY_ABLATION_COLUMNS)


def write_stage8_summary(
    path: Path,
    config: dict[str, Any],
    samples: list[dict[str, Any]],
    dataset_checks: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_csv(Path(config["outputs"]["ablation_summary_csv"])) if Path(config["outputs"]["ablation_summary_csv"]).exists() else []
    metrics_by_model = {row["model_name"]: row for row in rows}
    with_row = metrics_by_model.get("egnn_with_coords")
    without_row = metrics_by_model.get("egnn_without_coords")
    gap_text = "not_available"
    high_without_notes = "not_evaluated"
    if with_row and without_row:
        with_f1 = float(with_row.get("test_macro_f1", "0") or 0)
        without_f1 = float(without_row.get("test_macro_f1", "0") or 0)
        gap = with_f1 - without_f1
        gap_text = f"{gap:.8f}"
        if without_f1 >= 0.80:
            high_without_notes = (
                "without_coords test macro_f1 is high; inspect whether edge_index / graph topology, "
                "task ease, unchanged feature check failures, parent leakage, or n_nodes / n_edges "
                "indirectly reveal labels."
            )
        else:
            high_without_notes = "without_coords is not high by the 0.80 macro_f1 diagnostic threshold."
    low_performance_notes = "not_available"
    if with_row and without_row:
        with_f1 = float(with_row.get("test_macro_f1", "0") or 0)
        without_f1 = float(without_row.get("test_macro_f1", "0") or 0)
        if with_f1 < 0.40 and without_f1 < 0.40:
            low_performance_notes = (
                "both models are near chance; this indicates underfitting or an insufficiently separable "
                "geometry task under the current EGNN-like architecture, not successful coordinate validation."
            )
        else:
            low_performance_notes = "at least one model is above the 0.40 macro_f1 low-performance threshold."
    label_counts = Counter(sample["label"] for sample in samples)
    split_counts = Counter(sample.get("split", "") for sample in samples)
    text = """# Stage 8 Geometry EGNN Coordinate Ablation Summary

## Scope
Stage 8 uses the Stage 7 geometry-sensitive synthetic dataset to retrain
pure PyTorch EGNN-like classifiers with and without coordinate input.

## Dataset Boundary
- Stage 7 geometry-sensitive synthetic dataset is the only training input.
- 9D features in synthetic variants are preserved from parent graph samples.
- Labels are generated from coordinate perturbations, not real TEM defects.
- This result cannot represent real TEM defect / vacancy recognition
  performance.

## Coordinate Ablation Boundary
- with_coords uses features plus rel_coords and squared pairwise distance in
  edge messages.
- without_coords still uses edge_index topology for graph message passing.
- without_coords cannot use rel_coords or squared_distance.
- The with/without gap is an engineering check of the coordinate pathway.

## Dataset Checks
"""
    text += (
        f"- n_samples: {dataset_checks['n_samples']}\n"
        f"- n_parents: {dataset_checks['n_parents']}\n"
        f"- label_counts: {dict(label_counts)}\n"
        f"- split_counts: {dict(split_counts)}\n"
        f"- feature_unchanged_check_pass: {bool_text(dataset_checks['feature_unchanged_check_pass'])}\n"
        f"- edge_index_unchanged_check_pass: {bool_text(dataset_checks['edge_index_unchanged_check_pass'])}\n"
        f"- node_edge_leakage_possible: {bool_text(dataset_checks['node_edge_leakage_possible'])}\n"
        f"- min_variants_per_parent: {dataset_checks['min_variants_per_parent']}\n"
    )
    text += """
## Ablation Results
| model_name | use_coords | test_accuracy | test_macro_f1 | geometry_normal_f1 | point_distortion_like_f1 | line_distortion_like_f1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
"""
    for row in rows:
        text += (
            f"| {row['model_name']} | {row['use_coords']} | {row['test_accuracy']} | "
            f"{row['test_macro_f1']} | {row['geometry_normal_f1']} | "
            f"{row['point_distortion_like_f1']} | {row['line_distortion_like_f1']} |\n"
        )
    text += f"""
## Diagnostic Notes
- with_coords_minus_without_coords_macro_f1: {gap_text}
- high_without_coords_diagnostic: {high_without_notes}
- low_performance_diagnostic: {low_performance_notes}
- If with_coords is clearly better, this synthetic task created a
  coordinate-sensitive engineering scenario.
- If the gap is small, continue checking topology leakage, task ease, feature
  invariance, parent split leakage, and n_nodes / n_edges label leakage.

## Outputs
- ablation_summary_csv: {config['outputs']['ablation_summary_csv']}
- training_curves_png: {config['outputs']['training_curves_png']}
- ablation_barplot_png: {config['outputs']['ablation_barplot_png']}
- summary_md: {config['outputs']['summary_md']}

## Guardrails
This stage did not run ResNet and did not make real defect / vacancy claims.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def append_ara_documents(config: dict[str, Any], metrics: dict[str, Any]) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section = f"""

## Stage 8 Geometry EGNN Training - {timestamp}

### Goal
Train {metrics['model_name']} on the Stage 7 geometry-sensitive synthetic graph
classification dataset.

### Results
- use_coords: {str(metrics['use_coords']).lower()}
- test_accuracy: {metrics['test']['accuracy']:.8f}
- test_macro_f1: {metrics['test']['macro_f1']:.8f}
- n_train: {metrics['n_train']}
- n_val: {metrics['n_val']}
- n_test: {metrics['n_test']}
- label_sources: {metrics['test']['label_sources']}
- feature_unchanged_check_pass: {bool_text(metrics['dataset_checks']['feature_unchanged_check_pass'])}
- edge_index_unchanged_check_pass: {bool_text(metrics['dataset_checks']['edge_index_unchanged_check_pass'])}

### Label Boundary
Metrics are for geometry-sensitive synthetic labels only. They are not real TEM
defect or vacancy performance claims.

### Guardrails
This stage did not run ResNet and did not claim original-paper real MoS2
vacancy-line performance.
"""
    append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    append_text(
        Path(ara["skills"]["egnn_defect_classification"]),
        "# egnn-defect-classification\n",
        f"""

## Stage 8 Geometry EGNN Coordinate Ablation
- Config: configs/stage8_geometry_egnn_train.yaml.
- Script: scripts/stage8_train_geometry_egnn.py.
- Model: {metrics['model_name']}.
- use_coords: {str(metrics['use_coords']).lower()}.
- Test accuracy: {metrics['test']['accuracy']:.8f}.
- Test macro F1: {metrics['test']['macro_f1']:.8f}.
- without_coords still uses edge_index topology but not rel_coords or
  squared_distance.
- Metrics are geometry-sensitive synthetic-label engineering results only, not
  real defect ground-truth performance.
""",
    )
    append_stage8_claims(Path(ara["claims_path"]))
    update_task_graph(Path(ara["task_graph_path"]))


def append_stage8_claims(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Claims\n"
    if "Stage 8 Geometry EGNN Claims" in existing:
        return
    section = """

## Stage 8 Geometry EGNN Claims

### Can Claim
- Completed EGNN with/without coordinate ablation on a geometry-sensitive synthetic task.
- Produced auditable training curves, confusion matrices, and test metrics.
- Verified whether the current engineering implementation can use coordinate
  information.

### Cannot Claim
- Cannot claim geometry synthetic labels are real vacancy / defect labels.
- Cannot claim these results are equivalent to the original paper's real MoS2
  vacancy-line experiment.
- Cannot claim the model has real material-defect recognition capability.
"""
    path.write_text(existing + section, encoding="utf-8", newline="\n")


def update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "version: 1\nproject: TEM-Graph-ARA-Repro\nstatus: stage8_geometry_egnn_training_complete\n",
            encoding="utf-8",
            newline="\n",
        )
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("status: "):
            lines[index] = "status: stage8_geometry_egnn_training_complete"
            break
    text = "\n".join(lines) + "\n"
    if "id: stage8_geometry_egnn_training" not in text:
        marker = "  - id: stage7_ara_reproduction_report\n"
        node = (
            "  - id: stage8_geometry_egnn_training\n"
            "    title: Geometry-sensitive EGNN coordinate ablation\n"
            "    status: completed\n"
            "    outputs:\n"
            "      - outputs/stage8_geometry_egnn/egnn_with_coords/best_model.pt\n"
            "      - outputs/stage8_geometry_egnn/egnn_with_coords/metrics.json\n"
            "      - outputs/stage8_geometry_egnn/egnn_without_coords/best_model.pt\n"
            "      - outputs/stage8_geometry_egnn/egnn_without_coords/metrics.json\n"
            "      - outputs/stage8_geometry_egnn/geometry_egnn_ablation_summary.csv\n"
            "      - outputs/stage8_geometry_egnn/stage8_geometry_egnn_summary.md\n"
        )
        text = text.replace(marker, node + marker, 1)
    text = text.replace(
        "  - from: stage7_geometry_sensitive_dataset\n"
        "    to: stage7_ara_reproduction_report\n",
        "  - from: stage7_geometry_sensitive_dataset\n"
        "    to: stage8_geometry_egnn_training\n"
        "  - from: stage8_geometry_egnn_training\n"
        "    to: stage7_ara_reproduction_report\n",
        1,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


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


def append_text(path: Path, default_header: str, section: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else default_header
    path.write_text(existing + section, encoding="utf-8", newline="\n")


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Stage 8 EGNN on geometry-sensitive synthetic labels")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    parser.add_argument("--use_coords", required=True, help="true or false")
    args = parser.parse_args(argv)
    result = train_geometry_from_config(args.config, parse_bool(args.use_coords))
    print(json.dumps(make_json_safe(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
