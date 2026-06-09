"""Pure PyTorch EGNN-like model and graph batching utilities."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def collate_graphs(samples: list[dict[str, Any]], label_to_index: dict[str, int]) -> dict[str, Any]:
    node_features = []
    rel_coords = []
    edge_indices = []
    graph_batch_index = []
    labels = []
    sample_ids = []
    parent_ids = []
    label_sources = []
    node_offset = 0

    for graph_index, sample in enumerate(samples):
        features = torch.tensor(sample["features"], dtype=torch.float32)
        coords = torch.tensor(sample["rel_coords"], dtype=torch.float32)
        n_nodes = int(features.shape[0])
        edge_index = torch.tensor(sample["edge_index"], dtype=torch.long)
        if edge_index.numel() == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_indices.append(edge_index + node_offset)
        node_features.append(features)
        rel_coords.append(coords)
        graph_batch_index.extend([graph_index] * n_nodes)
        labels.append(label_to_index[sample["label"]])
        sample_ids.append(sample.get("synthetic_sample_id", sample.get("sample_id", "")))
        parent_ids.append(sample.get("synthetic_parent_sample_id", sample.get("sample_id", "")))
        label_sources.append(sample.get("label_source", ""))
        node_offset += n_nodes

    return {
        "node_features": torch.cat(node_features, dim=0),
        "rel_coords": torch.cat(rel_coords, dim=0),
        "edge_index": torch.cat(edge_indices, dim=1) if edge_indices else torch.zeros((2, 0), dtype=torch.long),
        "graph_batch_index": torch.tensor(graph_batch_index, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "sample_ids": sample_ids,
        "synthetic_parent_sample_ids": parent_ids,
        "label_sources": label_sources,
        "n_graphs": len(samples),
    }


class EGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, use_coords: bool) -> None:
        super().__init__()
        self.use_coords = use_coords
        edge_input_dim = hidden_dim * 2 + (1 if use_coords else 0)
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

    def forward(
        self,
        h: torch.Tensor,
        rel_coords: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.shape[1] == 0:
            aggregated = torch.zeros_like(h)
        else:
            src = edge_index[0]
            dst = edge_index[1]
            edge_parts = [h[src], h[dst]]
            if self.use_coords:
                squared_distance = ((rel_coords[src] - rel_coords[dst]) ** 2).sum(dim=1, keepdim=True)
                edge_parts.append(squared_distance)
            messages = self.edge_mlp(torch.cat(edge_parts, dim=1))
            aggregated = torch.zeros_like(h)
            aggregated.index_add_(0, dst, messages)
        update = self.node_mlp(torch.cat([h, aggregated], dim=1))
        return self.norm(h + update)


class EGNNClassifier(nn.Module):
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
        self.input_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList(EGNNLayer(hidden_dim, use_coords) for _ in range(n_layers))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch: dict[str, Any]) -> torch.Tensor:
        h = self.input_proj(batch["node_features"])
        rel_coords = batch["rel_coords"]
        edge_index = batch["edge_index"]
        for layer in self.layers:
            h = layer(h, rel_coords, edge_index)
        pooled = graph_mean_pool(h, batch["graph_batch_index"], int(batch["n_graphs"]))
        return self.classifier(pooled)


def graph_mean_pool(h: torch.Tensor, graph_batch_index: torch.Tensor, n_graphs: int) -> torch.Tensor:
    pooled = torch.zeros((n_graphs, h.shape[1]), dtype=h.dtype, device=h.device)
    pooled.index_add_(0, graph_batch_index, h)
    counts = torch.bincount(graph_batch_index, minlength=n_graphs).clamp_min(1).to(h.device).unsqueeze(1)
    return pooled / counts


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = dict(batch)
    for key in ("node_features", "rel_coords", "edge_index", "graph_batch_index", "labels"):
        moved[key] = batch[key].to(device)
    return moved


def classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
) -> dict[str, Any]:
    n_classes = len(class_names)
    confusion = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for true, pred in zip(y_true, y_pred):
        confusion[int(true)][int(pred)] += 1

    per_class_precision: dict[str, float] = {}
    per_class_recall: dict[str, float] = {}
    per_class_f1: dict[str, float] = {}
    for index, name in enumerate(class_names):
        tp = confusion[index][index]
        fp = sum(confusion[row][index] for row in range(n_classes) if row != index)
        fn = sum(confusion[index][col] for col in range(n_classes) if col != index)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class_precision[name] = precision
        per_class_recall[name] = recall
        per_class_f1[name] = f1

    total = len(y_true)
    correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_precision": sum(per_class_precision.values()) / n_classes,
        "macro_recall": sum(per_class_recall.values()) / n_classes,
        "macro_f1": sum(per_class_f1.values()) / n_classes,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "confusion_matrix": confusion,
    }
