# ARA Trace Visualization README

## Files

- `graph.json`: machine-readable research DAG for agents or ARA / Orchestra-like platforms.
- `graph.mmd`: Mermaid DAG for visual rendering in tools that support Mermaid.
- `trace_dashboard.html`: local human-readable dashboard with valid pipeline, invalidated pipeline, stage I/O, failures, claims, and evidence links.
- `trace_dashboard_zh.html`: Chinese local dashboard for advisor / Chinese-language review.
- `failure_timeline.html`: local HTML page focused on failure / negative-result chronology.
- `failure_registry.csv`: canonical machine-readable failure table.
- `failure_registry.md`: human-readable failure registry.
- `reproduction_trace.md`: current valid and invalidated pipeline trace.

## How To Read

1. Open `trace_dashboard.html` first for an English compact overview, or `trace_dashboard_zh.html` for Chinese review.
2. Open `failure_timeline.html` to audit failure causes and fixes.
3. Use `graph.mmd` in Mermaid to visualize the DAG.
4. Use `graph.json` for platform import or downstream agent processing.

## Evidence Policy

No missing evidence was fabricated. If a referenced file is unavailable in a future export, mark it as `missing_evidence` in `graph.json` and in the export evidence README.

## Claim Boundary

This trace supports engineering reproduction and synthetic-task diagnostics. It does not support claims of real TEM defect recognition, real vacancy labels, or original-paper real MoS2 vacancy F1 reproduction.
