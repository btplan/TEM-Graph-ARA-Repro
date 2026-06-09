"""Apply manual graph-topology QA decisions to corrected Stage 3 graph stats."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from tem_graph_ara.stage1_data_audit import load_config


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

MANUAL_QA_COLUMNS = [
    "image_id",
    "position_alignment_ok",
    "graph_topology_ok",
    "train_candidate_before",
    "train_candidate_after",
    "manual_decision",
    "notes",
]


def apply_manual_graph_qa(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    graph_stats_csv = Path(config["inputs"]["graph_stats_csv"])
    manual_graph_qa_csv = Path(config["outputs"]["manual_graph_qa_csv"])
    summary_md = Path(config["outputs"]["summary_md"])

    stats_rows = _read_csv(graph_stats_csv)
    fieldnames = _fieldnames(graph_stats_csv, GRAPH_STATS_COLUMNS)
    rows_by_id = {row["image_id"]: row for row in stats_rows}
    manual_rows: list[dict[str, str]] = []
    updated_images: list[str] = []

    for decision in _decision_items(config.get("decisions", {})):
        image_id = str(decision["image_id"])
        stats_row = rows_by_id.get(image_id)
        train_before = stats_row.get("train_candidate", "") if stats_row else ""
        train_after = _bool_string(decision.get("train_candidate_after", False))
        decision_notes = str(decision.get("notes", ""))
        manual_row = {
            "image_id": image_id,
            "position_alignment_ok": _bool_string(decision.get("position_alignment_ok", False)),
            "graph_topology_ok": _bool_string(decision.get("graph_topology_ok", False)),
            "train_candidate_before": train_before,
            "train_candidate_after": train_after,
            "manual_decision": str(decision.get("manual_decision", "")),
            "notes": decision_notes,
        }
        if stats_row is None:
            manual_row["notes"] = _append_notes(decision_notes, "missing_in_graph_stats")
            manual_rows.append(manual_row)
            continue

        stats_row["train_candidate"] = train_after
        stats_row["notes"] = _append_notes(stats_row.get("notes", ""), decision_notes)
        updated_images.append(image_id)
        manual_rows.append(manual_row)

    _write_csv(graph_stats_csv, stats_rows, fieldnames)
    _write_csv(manual_graph_qa_csv, manual_rows, MANUAL_QA_COLUMNS)
    _write_summary(summary_md, stats_rows, manual_rows, config)
    _append_ara_documents(config, stats_rows, manual_rows)

    train_candidates = [row["image_id"] for row in stats_rows if row.get("train_candidate") == "true"]
    qa_only = [row["image_id"] for row in stats_rows if row.get("train_candidate") == "false"]
    return {
        "updated_images": updated_images,
        "graph_stats_csv": str(graph_stats_csv),
        "manual_graph_qa_csv": str(manual_graph_qa_csv),
        "summary_md": str(summary_md),
        "train_candidate_images": train_candidates,
        "qa_only_images": qa_only,
    }


def _append_notes(existing: str, additions: str) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for source in (existing, additions):
        for token in source.split(";"):
            cleaned = token.strip()
            if not cleaned or cleaned in seen:
                continue
            tokens.append(cleaned)
            seen.add(cleaned)
    return ";".join(tokens)


def _decision_items(raw_decisions: Any) -> list[dict[str, Any]]:
    if isinstance(raw_decisions, dict):
        decisions: list[dict[str, Any]] = []
        for image_id, value in raw_decisions.items():
            if isinstance(value, dict):
                decision = dict(value)
            else:
                decision = {}
            decision["image_id"] = _strip_optional_quotes(str(image_id))
            decisions.append(decision)
        return decisions
    if isinstance(raw_decisions, list):
        return [dict(item) for item in raw_decisions if isinstance(item, dict)]
    return []


def _strip_optional_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _write_summary(
    path: Path,
    stats_rows: list[dict[str, str]],
    manual_rows: list[dict[str, str]],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pass_count = sum(row.get("status") == "pass" for row in stats_rows)
    train_ids = [row["image_id"] for row in stats_rows if row.get("train_candidate") == "true"]
    qa_only_ids = [row["image_id"] for row in stats_rows if row.get("train_candidate") == "false"]
    text = f"""# Stage 3 Corrected Delaunay Graph Summary

## Scope
This summary describes the corrected Stage 3 Delaunay atom graphs and the Stage
3c manual graph-topology QA updates.

## Input Correction
- This stage uses Stage 2c corrected centers only.
- Old Stage 3 outputs were based on incorrect raw_xy coordinates and are invalid.
- The current corrected Delaunay graphs are the valid inputs for later graph
  sample extraction.
- This stage only generates atom graphs. It does not generate normal / defect /
  vacancy classification labels.

## Manual Graph QA
- Stage 3c did not rerun Delaunay and did not modify nodes, edges, or overlays.
- 08092 keeps status=pass because position alignment and graph execution are not
  failures, but train_candidate=false because the topology is pairwise/sparse.
- 13825 keeps status=pass because graph execution succeeded, but
  train_candidate=false because the topology is chain-like / row-only.
- QA-only images can be used for visual checks or failure-case documentation,
  not as the first main EGNN training graph set.

## Results
- processed_images: {len(stats_rows)}
- pass_graphs: {pass_count}
- train_candidate_graphs_after_manual_QA: {len(train_ids)}
- train_candidate_image_ids: {", ".join(train_ids)}
- QA_only_or_not_for_main_training_image_ids: {", ".join(qa_only_ids)}
- graph_stats_csv: {config["inputs"]["graph_stats_csv"]}
- manual_graph_qa_csv: {config["outputs"]["manual_graph_qa_csv"]}

## Per-Image Stats
| image_id | n_nodes | n_edges | status | train_candidate | notes |
| --- | ---: | ---: | --- | --- | --- |
"""
    for row in stats_rows:
        text += (
            f"| {row['image_id']} | {row['n_nodes']} | {row['n_edges']} | "
            f"{row['status']} | {row['train_candidate']} | {row.get('notes', '')} |\n"
        )

    text += "\n## Manual QA Decisions\n"
    text += "| image_id | position_alignment_ok | graph_topology_ok | before | after | decision | notes |\n"
    text += "| --- | --- | --- | --- | --- | --- | --- |\n"
    for row in manual_rows:
        text += (
            f"| {row['image_id']} | {row['position_alignment_ok']} | "
            f"{row['graph_topology_ok']} | {row['train_candidate_before']} | "
            f"{row['train_candidate_after']} | {row['manual_decision']} | {row['notes']} |\n"
        )

    text += """
## Guardrails
- Stage 4 graph sample extraction may proceed only from the corrected Stage 3
  outputs after applying graph_stats.csv train_candidate filtering.
- The main Stage 4 flow should default to train_candidate=true images.
- This QA step still does not create weak labels, graph labels, EGNN code,
  ResNet code, or training outputs.
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def _append_ara_documents(
    config: dict[str, Any],
    stats_rows: list[dict[str, str]],
    manual_rows: list[dict[str, str]],
) -> None:
    ara = config.get("ara", {})
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    train_ids = [row["image_id"] for row in stats_rows if row.get("train_candidate") == "true"]
    qa_only_ids = [row["image_id"] for row in stats_rows if row.get("train_candidate") == "false"]
    decisions_text = ", ".join(
        f"{row['image_id']}:{row['train_candidate_before']}->{row['train_candidate_after']}"
        for row in manual_rows
    )
    section = f"""

## Stage 3c Manual Graph QA - {timestamp}

### Goal
Apply human graph-topology QA to corrected Stage 3 graph_stats.csv without
rerunning Delaunay or creating downstream graph samples.

### Results
- manual_decisions: {decisions_text}
- final_train_candidate_images: {", ".join(train_ids)}
- QA_only_or_not_for_main_training_images: {", ".join(qa_only_ids)}
- graph_stats_csv: {config["inputs"]["graph_stats_csv"]}
- manual_graph_qa_csv: {config["outputs"]["manual_graph_qa_csv"]}

### Interpretation
08092 and 13825 keep status=pass because position alignment and programmatic
graph construction succeeded. They are manually excluded from the main training
candidate set because their graph topology is not a clear 2D near-neighbor
network.

### Guardrails
This stage did not rerun Delaunay, create graph samples, create weak labels,
write EGNN/ResNet code, or train models. Stage 4 should use train_candidate=true
graphs by default and keep QA-only graphs out of the first main training set.
"""
    _append_text(Path(ara["exploration_log_path"]), "# Exploration Log\n", section)
    _append_text(Path(ara["evidence_path"]), "# Evidence\n", section)
    _append_text(
        Path(ara["skills"]["delaunay_graph_construction"]),
        "# delaunay-graph-construction\n",
        f"""

## Stage 3c Manual Graph QA
- Config: configs/stage3c_manual_graph_qa.yaml.
- Script: scripts/stage3c_manual_graph_qa.py.
- Input: {config["inputs"]["graph_stats_csv"]}.
- Outputs: {config["outputs"]["manual_graph_qa_csv"]} and updated
  {config["inputs"]["graph_stats_csv"]}.
- Manual QA can set train_candidate=false while preserving status=pass when the
  graph was generated successfully but the topology is unsuitable for main
  training.
- 08092 is retained as QA/failure-case evidence because the corrected positions
  align, but the graph is pairwise or sparse rather than a clear 2D neighbor
  network.
- 13825 is retained as QA/failure-case evidence because the corrected positions
  align, but the graph is chain-like / row-only.
- Stage 4 should default to final train_candidate=true graph IDs:
  {", ".join(train_ids)}.
""",
    )
    _update_task_graph(Path(ara["task_graph_path"]))


def _update_task_graph(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            """version: 1
project: TEM-Graph-ARA-Repro
status: stage3c_manual_graph_qa_complete
nodes:
  - id: stage3c_manual_graph_qa
    title: Manual graph topology QA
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
            lines[index] = "status: stage3c_manual_graph_qa_complete"
            break
    text = "\n".join(lines) + "\n"

    if "id: stage3c_manual_graph_qa" not in text:
        marker = "  - id: stage4_feature_and_weak_label_generation\n"
        node = (
            "  - id: stage3c_manual_graph_qa\n"
            "    title: Manual graph topology QA\n"
            "    status: completed\n"
            "    outputs:\n"
            "      - outputs/stage3_corrected/manual_graph_qa.csv\n"
            "      - outputs/stage3_corrected/graph_stats.csv\n"
            "      - outputs/stage3_corrected/stage3_corrected_summary.md\n"
        )
        text = text.replace(marker, node + marker, 1)

    text = text.replace(
        "  - from: stage3_delaunay_graph_construction\n"
        "    to: stage4_feature_and_weak_label_generation\n",
        "  - from: stage3_delaunay_graph_construction\n"
        "    to: stage3c_manual_graph_qa\n"
        "  - from: stage3c_manual_graph_qa\n"
        "    to: stage4_feature_and_weak_label_generation\n",
        1,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def _bool_string(value: Any) -> str:
    if isinstance(value, str):
        return "true" if value.lower() == "true" else "false"
    return "true" if bool(value) else "false"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _fieldnames(path: Path, fallback: list[str]) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            row = next(reader)
        except StopIteration:
            return fallback
    return row or fallback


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
    parser = argparse.ArgumentParser(description="Apply Stage 3c manual graph QA updates")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    result = apply_manual_graph_qa(args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
