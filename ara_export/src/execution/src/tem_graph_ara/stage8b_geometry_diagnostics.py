"""Stage 8b geometry-task separability diagnostics and statistics baselines."""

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

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tem_graph_ara.stage1_data_audit import load_config
from tem_graph_ara.stage2_position_centers import write_rgb_png
from tem_graph_ara.stage6_egnn import classification_metrics
from tem_graph_ara.stage6_train_egnn import make_json_safe, write_confusion_matrix_png


GEOMETRY_FEATURE_NAMES = [
    "n_nodes",
    "n_edges",
    "mean_pairwise_distance",
    "std_pairwise_distance",
    "max_pairwise_distance",
    "mean_edge_length",
    "std_edge_length",
    "max_edge_length",
    "center_to_neighbors_mean_distance",
    "center_to_neighbors_std_distance",
    "rel_coord_x_std",
    "rel_coord_y_std",
    "covariance_eigenvalue_ratio",
    "pca_first_eigenvalue",
    "pca_second_eigenvalue",
    "anisotropy_ratio",
    "mean_distance_to_center",
    "max_distance_to_center",
]


def run_stage8b_diagnostics(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    class_names = list(
        config.get("labels", {}).get(
            "class_names",
            ["geometry_normal", "point_distortion_like", "line_distortion_like"],
        )
    )
    for path_value in config["outputs"].values():
        Path(path_value).parent.mkdir(parents=True, exist_ok=True)
    samples = load_geometry_samples(Path(config["inputs"]["geometry_graph_samples_pkl"]))
    stats_rows = [geometry_stats_row(sample) for sample in samples]
    write_csv(Path(config["outputs"]["geometry_stat_features_csv"]), stats_rows, stat_columns())
    by_label_rows = summarize_stats_by_label(stats_rows, class_names)
    write_csv(
        Path(config["outputs"]["geometry_stat_by_label_csv"]),
        by_label_rows,
        ["label", "feature", "n_samples", "mean", "std", "min", "max"],
    )
    write_geometry_distribution_png(Path(config["outputs"]["geometry_stat_distribution_png"]), by_label_rows, class_names)
    baseline_rows, best_matrix, best_model_name = run_statistics_baselines(stats_rows, class_names, seed)
    write_csv(
        Path(config["outputs"]["geometry_stats_baseline_metrics_csv"]),
        baseline_rows,
        [
            "model_name",
            "split",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "geometry_normal_f1",
            "point_distortion_like_f1",
            "line_distortion_like_f1",
            "n_train",
            "n_val",
            "n_test",
            "notes",
        ],
    )
    write_confusion_matrix_png(Path(config["outputs"]["geometry_stats_baseline_confusion_matrix_png"]), best_matrix)
    baseline_test_best = max(
        (float(row["macro_f1"]) for row in baseline_rows if row["split"] == "test"),
        default=0.0,
    )
    stage8_rows = read_csv(Path(config["inputs"]["stage8_dir"]) / "geometry_egnn_ablation_summary.csv")
    write_geometry_report(
        Path(config["outputs"]["geometry_diagnostic_report_md"]),
        stats_rows,
        by_label_rows,
        baseline_rows,
        best_model_name,
        stage8_rows,
    )
    write_final_report(Path(config["outputs"]["final_diagnostic_report_md"]), config)
    append_ara_documents(config, baseline_test_best, "diagnostics_only")

    return {
        "n_samples": len(samples),
        "geometry_stat_features_csv": str(Path(config["outputs"]["geometry_stat_features_csv"])),
        "geometry_stat_by_label_csv": str(Path(config["outputs"]["geometry_stat_by_label_csv"])),
        "geometry_stats_baseline_metrics_csv": str(Path(config["outputs"]["geometry_stats_baseline_metrics_csv"])),
        "geometry_stats_baseline_best_test_macro_f1": baseline_test_best,
        "best_baseline_model": best_model_name,
        "geometry_diagnostic_report_md": str(Path(config["outputs"]["geometry_diagnostic_report_md"])),
        "final_diagnostic_report_md": str(Path(config["outputs"]["final_diagnostic_report_md"])),
    }


def load_geometry_samples(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as handle:
        samples = pickle.load(handle)
    return [sample for sample in samples if bool(sample.get("main_train_candidate", False))]


def geometry_stats_row(sample: dict[str, Any]) -> dict[str, str]:
    coords = np.asarray(sample.get("rel_coords", []), dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        coords = np.zeros((0, 2), dtype=np.float64)
    edge_index = sample.get("edge_index", [[], []])
    srcs = list(edge_index[0]) if len(edge_index) >= 1 else []
    dsts = list(edge_index[1]) if len(edge_index) >= 2 else []
    n_nodes = int(coords.shape[0])
    n_edges = len(srcs)

    pairwise = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            pairwise.append(float(np.linalg.norm(coords[i] - coords[j])))
    edge_lengths = []
    for src, dst in zip(srcs, dsts):
        src_i = int(src)
        dst_i = int(dst)
        if 0 <= src_i < n_nodes and 0 <= dst_i < n_nodes:
            edge_lengths.append(float(np.linalg.norm(coords[src_i] - coords[dst_i])))

    center_index = int(sample.get("center_node_local_index", 0) or 0)
    center = coords[center_index] if 0 <= center_index < n_nodes else np.zeros(2, dtype=np.float64)
    neighbor_ids = set()
    for src, dst in zip(srcs, dsts):
        if int(src) == center_index:
            neighbor_ids.add(int(dst))
        if int(dst) == center_index:
            neighbor_ids.add(int(src))
    center_neighbor_distances = [
        float(np.linalg.norm(coords[index] - center))
        for index in sorted(neighbor_ids)
        if 0 <= index < n_nodes
    ]
    center_distances = [float(np.linalg.norm(coord - center)) for coord in coords]

    if n_nodes >= 2:
        cov = np.cov(coords, rowvar=False, bias=True)
        eig = np.linalg.eigvalsh(cov)
        eig = np.sort(np.maximum(eig, 0.0))[::-1]
    else:
        eig = np.asarray([0.0, 0.0], dtype=np.float64)
    eig1 = float(eig[0])
    eig2 = float(eig[1]) if len(eig) > 1 else 0.0
    eps = 1e-12
    row = {
        "geometry_sample_id": str(sample.get("geometry_sample_id", "")),
        "geometry_parent_sample_id": str(sample.get("geometry_parent_sample_id", "")),
        "image_id": str(sample.get("image_id", "")),
        "split": str(sample.get("split", "")),
        "label": str(sample.get("label", "")),
        "label_source": str(sample.get("label_source", "")),
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "mean_pairwise_distance": safe_mean(pairwise),
        "std_pairwise_distance": safe_std(pairwise),
        "max_pairwise_distance": safe_max(pairwise),
        "mean_edge_length": safe_mean(edge_lengths),
        "std_edge_length": safe_std(edge_lengths),
        "max_edge_length": safe_max(edge_lengths),
        "center_to_neighbors_mean_distance": safe_mean(center_neighbor_distances),
        "center_to_neighbors_std_distance": safe_std(center_neighbor_distances),
        "rel_coord_x_std": float(np.std(coords[:, 0])) if n_nodes else 0.0,
        "rel_coord_y_std": float(np.std(coords[:, 1])) if n_nodes else 0.0,
        "covariance_eigenvalue_ratio": eig1 / max(eig2, eps),
        "pca_first_eigenvalue": eig1,
        "pca_second_eigenvalue": eig2,
        "anisotropy_ratio": (eig1 - eig2) / max(eig1 + eig2, eps),
        "mean_distance_to_center": safe_mean(center_distances),
        "max_distance_to_center": safe_max(center_distances),
    }
    return {key: format_value(value) for key, value in row.items()}


def summarize_stats_by_label(rows: list[dict[str, str]], class_names: list[str]) -> list[dict[str, str]]:
    out = []
    for label in class_names:
        label_rows = [row for row in rows if row["label"] == label]
        for feature in GEOMETRY_FEATURE_NAMES:
            values = [float(row[feature]) for row in label_rows]
            out.append(
                {
                    "label": label,
                    "feature": feature,
                    "n_samples": str(len(values)),
                    "mean": f"{safe_mean(values):.8f}",
                    "std": f"{safe_std(values):.8f}",
                    "min": f"{min(values) if values else 0.0:.8f}",
                    "max": f"{max(values) if values else 0.0:.8f}",
                }
            )
    return out


def run_statistics_baselines(
    stats_rows: list[dict[str, str]],
    class_names: list[str],
    seed: int,
) -> tuple[list[dict[str, str]], list[list[int]], str]:
    label_to_index = {label: index for index, label in enumerate(class_names)}
    split_rows = {split: [row for row in stats_rows if row["split"] == split] for split in ("train", "val", "test")}
    train_rows = split_rows["train"]
    models = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "RandomForest": RandomForestClassifier(n_estimators=120, random_state=seed, class_weight="balanced"),
    }
    rows = []
    best_test_f1 = -1.0
    best_matrix = [[0 for _ in class_names] for _ in class_names]
    best_model_name = ""
    x_train = matrix_from_rows(train_rows)
    y_train = labels_from_rows(train_rows, label_to_index)
    for model_name, model in models.items():
        model.fit(x_train, y_train)
        for split in ("train", "val", "test"):
            split_x = matrix_from_rows(split_rows[split])
            split_y = labels_from_rows(split_rows[split], label_to_index)
            pred = model.predict(split_x).tolist() if len(split_rows[split]) else []
            metrics = classification_metrics(split_y, pred, class_names)
            per_f1 = metrics["per_class_f1"]
            row = {
                "model_name": model_name,
                "split": split,
                "accuracy": f"{metrics['accuracy']:.8f}",
                "macro_precision": f"{metrics['macro_precision']:.8f}",
                "macro_recall": f"{metrics['macro_recall']:.8f}",
                "macro_f1": f"{metrics['macro_f1']:.8f}",
                "geometry_normal_f1": f"{per_f1.get('geometry_normal', 0.0):.8f}",
                "point_distortion_like_f1": f"{per_f1.get('point_distortion_like', 0.0):.8f}",
                "line_distortion_like_f1": f"{per_f1.get('line_distortion_like', 0.0):.8f}",
                "n_train": str(len(split_rows["train"])),
                "n_val": str(len(split_rows["val"])),
                "n_test": str(len(split_rows["test"])),
                "notes": "uses_geometry_statistics_only_no_9d_intensity_features",
            }
            rows.append(row)
            if split == "test" and metrics["macro_f1"] > best_test_f1:
                best_test_f1 = metrics["macro_f1"]
                best_matrix = metrics["confusion_matrix"]
                best_model_name = model_name
    return rows, best_matrix, best_model_name


def matrix_from_rows(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([[float(row[name]) for name in GEOMETRY_FEATURE_NAMES] for row in rows], dtype=np.float64)


def labels_from_rows(rows: list[dict[str, str]], label_to_index: dict[str, int]) -> list[int]:
    return [label_to_index[row["label"]] for row in rows]


def write_geometry_distribution_png(path: Path, by_label_rows: list[dict[str, str]], class_names: list[str]) -> None:
    selected = [
        "mean_pairwise_distance",
        "mean_edge_length",
        "covariance_eigenvalue_ratio",
        "anisotropy_ratio",
        "max_distance_to_center",
    ]
    width, height = 680, 260
    pixels = [[[255, 255, 255] for _ in range(width)] for _ in range(height)]
    lookup = {(row["label"], row["feature"]): float(row["mean"]) for row in by_label_rows}
    colors = {
        "geometry_normal": [40, 120, 230],
        "point_distortion_like": [230, 120, 40],
        "line_distortion_like": [30, 160, 80],
    }
    x = 35
    for feature in selected:
        values = [lookup.get((label, feature), 0.0) for label in class_names]
        max_value = max(values + [1e-6])
        for label, value in zip(class_names, values):
            bar_h = int((value / max_value) * 150)
            fill_rect(pixels, x, height - 35 - bar_h, 28, bar_h, colors.get(label, [120, 120, 120]))
            x += 32
        x += 55
    write_rgb_png(path, pixels, width, height)


def write_geometry_report(
    path: Path,
    stats_rows: list[dict[str, str]],
    by_label_rows: list[dict[str, str]],
    baseline_rows: list[dict[str, str]],
    best_model_name: str,
    stage8_rows: list[dict[str, str]],
) -> None:
    best_test = max((float(row["macro_f1"]) for row in baseline_rows if row["split"] == "test"), default=0.0)
    separability = (
        "geometry statistics baseline is clearly above random, so Stage 7 contains a learnable geometry signal."
        if best_test >= 0.50
        else "geometry statistics baseline is close to random, so Stage 7 geometry perturbation may be too weak or poorly designed."
    )
    text = f"""# Stage 8b Geometry Statistics Diagnostic Report

## Scope
This diagnostic uses only geometry statistics computed from rel_coords and
edge_index. It does not use 9D intensity features and does not modify Stage 7
data.

## Dataset
- n_samples: {len(stats_rows)}
- label_counts: {dict(Counter(row['label'] for row in stats_rows))}
- split_counts: {dict(Counter(row['split'] for row in stats_rows))}

## Geometry Separability
- best_statistics_baseline_model: {best_model_name}
- best_statistics_baseline_test_macro_f1: {best_test:.8f}
- interpretation: {separability}

## Stage 8 Reference
"""
    for row in stage8_rows:
        text += f"- {row.get('model_name')}: test_macro_f1={row.get('test_macro_f1')}, test_accuracy={row.get('test_accuracy')}\n"
    text += """
## Required Answers
- If geometry_normal / point_distortion_like / line_distortion_like are
  separable by these statistics, then the original Stage 8 EGNN coordinate
  injection is likely too weak.
- If they are not separable, Stage 7 perturbation strength or task design needs
  revision.
- These are synthetic geometry labels only, not real TEM defect labels.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def write_final_report(path: Path, config: dict[str, Any]) -> None:
    baseline_rows = read_csv(Path(config["outputs"]["geometry_stats_baseline_metrics_csv"]))
    enhanced_rows = read_csv(Path(config["outputs"]["enhanced_ablation_summary_csv"]))
    stage8_rows = read_csv(Path(config["inputs"]["stage8_dir"]) / "geometry_egnn_ablation_summary.csv")
    best_baseline = max((float(row["macro_f1"]) for row in baseline_rows if row.get("split") == "test"), default=0.0)
    enhanced = {row["model_name"]: row for row in enhanced_rows}
    with_f1 = float(enhanced.get("enhanced_egnn_with_coords", {}).get("test_macro_f1", "0") or 0)
    without_f1 = float(enhanced.get("enhanced_egnn_without_coords", {}).get("test_macro_f1", "0") or 0)
    gap = with_f1 - without_f1 if enhanced_rows else 0.0
    likely = infer_likely_stage8_failure(best_baseline, with_f1, without_f1)
    text = f"""# Stage 8b Final Diagnostic Report

## Stage 8 Failure
Stage 8 failure is not evidence that coordinates are useless. Stage 8 showed
loss near log(3) and accuracy near 1/3 for both ablations, which is closer to
underfitting / non-learning.

## Geometry Statistics Baseline
- best_test_macro_f1: {best_baseline:.8f}
- interpretation: {baseline_interpretation(best_baseline)}

## Enhanced EGNN
- enhanced_with_coords_test_macro_f1: {with_f1:.8f}
- enhanced_without_coords_test_macro_f1: {without_f1:.8f}
- with_minus_without_macro_f1: {gap:.8f}
- interpretation: {enhanced_interpretation(with_f1, without_f1)}
- caveat: {enhanced_caveat(with_f1, without_f1)}

## Most Likely Cause
{likely}

## Stage 8 Reference Metrics
"""
    for row in stage8_rows:
        text += f"- {row.get('model_name')}: test_macro_f1={row.get('test_macro_f1')}, test_accuracy={row.get('test_accuracy')}\n"
    text += """
## Required Answers
1. Stage 8 failure is most consistent with underfitting / non-learning; the
   final cause depends on whether statistics baselines and enhanced EGNN are
   above random.
2. geometry statistics baseline can diagnose whether the synthetic geometry
   task is separable without graph neural networks.
3. enhanced EGNN with_coords must be compared to enhanced without_coords before
   claiming coordinate pathway improvement.
4. If enhanced with_coords still cannot learn while statistics baseline is also
   random, Stage 7 should be rebuilt with stronger or cleaner geometry
   perturbations.
5. If enhanced with_coords learns and without_coords does not, the original
   Stage 8 failure likely came from weak coordinate injection.
6. These results still cannot claim real TEM defect / vacancy recognition
   performance.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def append_ara_documents(config: dict[str, Any], baseline_test_macro_f1: float, status: str) -> None:
    ara = config["ara"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section = f"""

## Stage 8b Geometry Diagnostics - {timestamp}

### Goal
Diagnose whether Stage 7 geometry labels are separable by geometry statistics
and prepare enhanced coordinate-injection EGNN comparison.

### Results
- status: {status}
- geometry_statistics_best_test_macro_f1: {baseline_test_macro_f1:.8f}

### Interpretation Boundary
Stage 8 random-level performance does not prove coordinates are useless. It
only motivates diagnosing task separability and coordinate injection strength.

### Guardrails
No ResNet baseline, Stage 7 data mutation, or real defect/vacancy claim was
made.
"""
    append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    append_text(
        Path(ara["skills"]["egnn_defect_classification"]),
        "# egnn-defect-classification\n",
        f"""

## Stage 8b Geometry Diagnostics
- Config: configs/stage8b_geometry_diagnostics.yaml.
- Script: scripts/stage8b_geometry_diagnostics.py.
- Uses geometry statistics only for the sklearn baseline; 9D intensity features
  are not used.
- Best geometry-statistics baseline test macro F1:
  {baseline_test_macro_f1:.8f}.
- This diagnostic separates geometry-task learnability from EGNN coordinate
  injection strength.
""",
    )
    append_stage8b_claims(Path(ara["claims_path"]))
    update_task_graph(Path(ara["task_graph_path"]))


def append_stage8b_claims(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Claims\n"
    if "Stage 8b Diagnostic Claims" in existing:
        return
    section = """

## Stage 8b Diagnostic Claims

### Can Claim
- Found that Stage 8 original geometry EGNN did not learn.
- Systematically diagnosed geometry-task separability and coordinate-injection
  issues.
- Verified whether enhanced coordinate inputs or reconstructed synthetic
  geometry tasks are needed.

### Cannot Claim
- Cannot claim Stage 8 random-level results prove coordinates are useless.
- Cannot claim the model reproduces the original paper's EGNN performance.
- Cannot claim geometry synthetic labels are real defect labels.
"""
    path.write_text(existing + section, encoding="utf-8", newline="\n")


def update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("version: 1\nproject: TEM-Graph-ARA-Repro\nstatus: stage8b_geometry_diagnostics_complete\n", encoding="utf-8")
        return
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("status: "):
            lines[index] = "status: stage8b_geometry_diagnostics_complete"
            break
    text = "\n".join(lines) + "\n"
    if "id: stage8b_geometry_diagnostics" not in text:
        marker = "  - id: stage7_ara_reproduction_report\n"
        node = (
            "  - id: stage8b_geometry_diagnostics\n"
            "    title: Geometry task separability and enhanced EGNN diagnostic\n"
            "    status: completed\n"
            "    outputs:\n"
            "      - outputs/stage8b/geometry_stat_features.csv\n"
            "      - outputs/stage8b/geometry_stats_baseline_metrics.csv\n"
            "      - outputs/stage8b/enhanced_geometry_egnn_ablation_summary.csv\n"
            "      - outputs/stage8b/stage8b_final_diagnostic_report.md\n"
        )
        text = text.replace(marker, node + marker, 1)
    text = text.replace(
        "  - from: stage8_geometry_egnn_training\n"
        "    to: stage7_ara_reproduction_report\n",
        "  - from: stage8_geometry_egnn_training\n"
        "    to: stage8b_geometry_diagnostics\n"
        "  - from: stage8b_geometry_diagnostics\n"
        "    to: stage7_ara_reproduction_report\n",
        1,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def stat_columns() -> list[str]:
    return [
        "geometry_sample_id",
        "geometry_parent_sample_id",
        "image_id",
        "split",
        "label",
        "label_source",
        *GEOMETRY_FEATURE_NAMES,
    ]


def safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def safe_std(values: list[float]) -> float:
    return float(np.std(values)) if values else 0.0


def safe_max(values: list[float]) -> float:
    return float(max(values)) if values else 0.0


def format_value(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "0.00000000"
        return f"{value:.8f}"
    return str(value)


def baseline_interpretation(value: float) -> str:
    if value >= 0.70:
        return "geometry statistics baseline is strong; Stage 7 contains separable geometry signal."
    if value >= 0.50:
        return "geometry statistics baseline is above random; Stage 7 likely contains some geometry signal."
    return "geometry statistics baseline is close to random; Stage 7 may need stronger geometry perturbations."


def enhanced_interpretation(with_f1: float, without_f1: float) -> str:
    if with_f1 - without_f1 >= 0.10 and with_f1 >= 0.50:
        return "enhanced with_coords is meaningfully better, supporting a coordinate-injection explanation."
    if with_f1 < 0.40 and without_f1 < 0.40:
        return "both enhanced models are weak; task separability or model capacity still needs diagnosis."
    return "coordinate advantage is not decisive under the current enhanced setup."


def enhanced_caveat(with_f1: float, without_f1: float) -> str:
    if with_f1 >= 0.95 and without_f1 <= 0.40:
        return "enhanced with_coords may solve this engineered synthetic task too easily; this validates coordinate access but not real-defect difficulty."
    return "no additional high-score caveat beyond the synthetic-label boundary."


def infer_likely_stage8_failure(best_baseline: float, with_f1: float, without_f1: float) -> str:
    if best_baseline >= 0.50 and with_f1 - without_f1 >= 0.10 and with_f1 >= 0.50:
        return "Most likely cause: original Stage 8 coordinate injection was too weak."
    if best_baseline < 0.40 and with_f1 < 0.40:
        return "Most likely cause: Stage 7 geometry task is not sufficiently separable and should be rebuilt."
    if best_baseline >= 0.50 and with_f1 < 0.40:
        return "Most likely cause: geometry signal exists, but enhanced EGNN still fails to exploit it."
    return "Most likely cause remains mixed; inspect statistics features, split shift, and model coordinate inputs."


def fill_rect(pixels: list[list[list[int]]], x0: int, y0: int, width: int, height: int, color: list[int]) -> None:
    for y in range(max(0, y0), min(len(pixels), y0 + height)):
        for x in range(max(0, x0), min(len(pixels[0]), x0 + width)):
            pixels[y][x] = color[:]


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 8b geometry diagnostics")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    result = run_stage8b_diagnostics(args.config)
    print(json.dumps(make_json_safe(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
