"""Finalize manually accepted Stage 1 v2 image selection."""

from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from tem_graph_ara.stage1_data_audit import load_config


SELECTED_COLUMNS = [
    "image_id",
    "image_path",
    "position_path",
    "radius_path",
    "position_radius_path",
    "width",
    "height",
    "split",
    "reviewer_decision",
    "include_in_stage2",
    "use_for_localization",
    "use_for_graph",
    "comment",
]


def finalize_selection(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    candidates_path = Path(config["inputs"]["selected_images_candidates_csv"])
    review_path = Path(config["inputs"]["manual_review_template_csv"])
    output_path = Path(config["outputs"]["selected_images_csv"])
    contact_sheet_path = Path(config["outputs"]["final_selected_contact_sheet_html"])
    summary_path = Path(config["outputs"]["stage1_summary_md"])

    candidates = _read_csv(candidates_path)
    review_rows = _read_csv(review_path)
    review_by_id = {row.get("image_id", ""): row for row in review_rows}

    selected_rows = []
    copied = []
    for candidate in candidates:
        image_id = candidate["image_id"]
        review = dict(review_by_id.get(image_id, {}))
        accepted = _accepted_review_fields(config)
        review.update(accepted)
        review["image_id"] = image_id
        copied_paths = _copy_candidate_files(candidate, config["selected_raw"])
        copied.append(copied_paths)
        selected_rows.append(
            {
                "image_id": image_id,
                "image_path": _path_for_csv(copied_paths["image_path"]),
                "position_path": _path_for_csv(copied_paths["position_path"]),
                "radius_path": _path_for_csv(copied_paths["radius_path"]),
                "position_radius_path": _path_for_csv(copied_paths["position_radius_path"]),
                "width": candidate.get("width", ""),
                "height": candidate.get("height", ""),
                "split": str(config["manual_acceptance"].get("split", "stage2_all")),
                "reviewer_decision": str(accepted["reviewer_decision"]),
                "include_in_stage2": _bool_text(accepted["include_in_stage2"]),
                "use_for_localization": _bool_text(accepted["use_for_localization"]),
                "use_for_graph": _bool_text(accepted["use_for_graph"]),
                "comment": str(accepted["comment"]),
            }
        )

    _write_csv(output_path, selected_rows, SELECTED_COLUMNS)
    _write_updated_review_template(review_path, review_rows, config)
    _write_final_contact_sheet(contact_sheet_path, selected_rows)
    _write_stage1_summary(summary_path, selected_rows, copied, config)
    _append_ara_documents(config, selected_rows)

    return {
        "selected_count": len(selected_rows),
        "image_ids": [row["image_id"] for row in selected_rows],
        "selected_images_csv": str(output_path),
        "final_selected_contact_sheet_html": str(contact_sheet_path),
        "stage1_summary_md": str(summary_path),
        "copied_dirs": {
            "images": config["selected_raw"]["images_dir"],
            "position": config["selected_raw"]["position_dir"],
            "radius": config["selected_raw"]["radius_dir"],
            "positionRadius": config["selected_raw"]["positionRadius_dir"],
        },
        "evidence_path": str(Path(config["ara"]["evidence_path"])),
    }


def _accepted_review_fields(config: dict[str, Any]) -> dict[str, Any]:
    acceptance = config["manual_acceptance"]
    return {
        "reviewer_decision": acceptance.get("reviewer_decision", "accept"),
        "include_in_stage2": acceptance.get("include_in_stage2", True),
        "use_for_localization": acceptance.get("use_for_localization", True),
        "use_for_graph": acceptance.get("use_for_graph", True),
        "comment": acceptance.get("comment", ""),
    }


def _copy_candidate_files(candidate: dict[str, str], selected_raw: dict[str, str]) -> dict[str, Path]:
    image_target = _copy_one(candidate["image_path"], Path(selected_raw["images_dir"]))
    position_target = _copy_one(candidate.get("position_path", ""), Path(selected_raw["position_dir"]))
    radius_target = _copy_one(candidate.get("radius_path", ""), Path(selected_raw["radius_dir"]))
    position_radius_source = candidate.get("positionRadius_path", "") or candidate.get(
        "position_radius_path", ""
    )
    position_radius_target = _copy_one(
        position_radius_source, Path(selected_raw["positionRadius_dir"])
    )
    return {
        "image_path": image_target,
        "position_path": position_target,
        "radius_path": radius_target,
        "position_radius_path": position_radius_target,
    }


def _copy_one(source_text: str, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    if not source_text:
        return Path("")
    source = Path(source_text)
    if not source.exists():
        return Path("")
    target = target_dir / source.name
    shutil.copy2(source, target)
    return target


def _write_updated_review_template(
    review_path: Path, review_rows: list[dict[str, str]], config: dict[str, Any]
) -> None:
    accepted = _accepted_review_fields(config)
    fieldnames = list(review_rows[0].keys()) if review_rows else ["image_id"]
    for column in (
        "reviewer_decision",
        "include_in_stage2",
        "use_for_localization",
        "use_for_graph",
        "comment",
    ):
        if column not in fieldnames:
            fieldnames.append(column)
    for row in review_rows:
        row["reviewer_decision"] = str(accepted["reviewer_decision"])
        row["include_in_stage2"] = _bool_text(accepted["include_in_stage2"])
        row["use_for_localization"] = _bool_text(accepted["use_for_localization"])
        row["use_for_graph"] = _bool_text(accepted["use_for_graph"])
        row["comment"] = str(accepted["comment"])
    _write_csv(review_path, review_rows, fieldnames)


def _write_final_contact_sheet(path: Path, selected_rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for row in selected_rows:
        uri = Path(row["image_path"]).resolve().as_uri()
        label = html.escape(f"{row['image_id']} accepted for Stage 2")
        cards.append(
            f"<figure><img src=\"{uri}\" alt=\"{label}\">"
            f"<figcaption>{label}<br>{html.escape(row['comment'])}</figcaption></figure>"
        )
    body = "\n".join(cards)
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Final Selected Stage 1 Images</title>
<style>
body {{ font-family: Georgia, serif; margin: 24px; background: #f3efe5; color: #1d1b16; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 18px; }}
figure {{ margin: 0; padding: 12px; background: #fffaf0; border: 1px solid #d8c29d; }}
img {{ width: 100%; max-height: 260px; object-fit: contain; background: #111; }}
figcaption {{ margin-top: 8px; font-size: 13px; line-height: 1.35; }}
</style>
</head>
<body>
<h1>Final Selected Stage 1 Images</h1>
<p>All listed v2 candidates were manually accepted for Stage 2 atom localization and Delaunay graph construction.</p>
<div class="grid">
{body}
</div>
</body>
</html>
""",
        encoding="utf-8",
        newline="\n",
    )


def _write_stage1_summary(
    path: Path,
    selected_rows: list[dict[str, str]],
    copied: list[dict[str, Path]],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_ids = ", ".join(row["image_id"] for row in selected_rows)
    text = f"""# Stage 1 Summary

## Final Selection
- selected_count: {len(selected_rows)}
- image_ids: {image_ids}
- selected_images_csv: {config["outputs"]["selected_images_csv"]}
- final_selected_contact_sheet_html: {config["outputs"]["final_selected_contact_sheet_html"]}

## Manual Review Decision
All 12 v2 candidate images were manually inspected and accepted for Stage 2.
The accepted comment is:

{config["manual_acceptance"]["comment"]}

## Copied Data Directories
- images: {config["selected_raw"]["images_dir"]}
- position: {config["selected_raw"]["position_dir"]}
- radius: {config["selected_raw"]["radius_dir"]}
- positionRadius: {config["selected_raw"]["positionRadius_dir"]}

## Interpretation Limits
- selected_images.csv is the formal Stage 2 input.
- position files are atom-localization references/labels.
- Graph classification labels do not yet have real manual labels.
- Later graph classification must use weak labels first or wait for additional
  manual graph labels.

## Copied File Check
"""
    for row, paths in zip(selected_rows, copied):
        text += (
            f"- {row['image_id']}: image={_path_for_csv(paths['image_path'])}; "
            f"position={_path_for_csv(paths['position_path'])}; "
            f"radius={_path_for_csv(paths['radius_path'])}; "
            f"positionRadius={_path_for_csv(paths['position_radius_path'])}\n"
        )
    path.write_text(text, encoding="utf-8", newline="\n")


def _append_ara_documents(config: dict[str, Any], selected_rows: list[dict[str, str]]) -> None:
    ara = config["ara"]
    image_ids = ", ".join(row["image_id"] for row in selected_rows)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_path = Path(ara["exploration_log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing_log = log_path.read_text(encoding="utf-8") if log_path.exists() else "# Exploration Log\n"
    log_path.write_text(
        existing_log + _ara_section(timestamp, selected_rows, config),
        encoding="utf-8",
        newline="\n",
    )

    evidence_path = Path(ara["evidence_path"])
    existing = evidence_path.read_text(encoding="utf-8") if evidence_path.exists() else "# Evidence\n"
    evidence_path.write_text(
        existing
        + f"""

## Stage 1 Final Selection - {timestamp}
- selected_count: {len(selected_rows)}
- image_ids: {image_ids}
- selected_images_csv: {config["outputs"]["selected_images_csv"]}
- final_selected_contact_sheet_html: {config["outputs"]["final_selected_contact_sheet_html"]}
- stage1_summary_md: {config["outputs"]["stage1_summary_md"]}
- selected_raw_images_dir: {config["selected_raw"]["images_dir"]}
- selected_raw_position_dir: {config["selected_raw"]["position_dir"]}
- selected_raw_radius_dir: {config["selected_raw"]["radius_dir"]}
- selected_raw_positionRadius_dir: {config["selected_raw"]["positionRadius_dir"]}
- limitation: graph classification labels are not real manual labels yet.
""",
        encoding="utf-8",
        newline="\n",
    )

    skill_path = Path(ara["skills"]["tem_image_selection"])
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    existing_skill = (
        skill_path.read_text(encoding="utf-8")
        if skill_path.exists()
        else "# tem-image-selection\n"
    )
    skill_path.write_text(
        existing_skill
        + f"""

## Stage 1 Final Selection
- Human decision: all 12 v2 candidates accepted.
- selected_images.csv is the formal input to Stage 2 atom localization.
- Copied images and companion files into data/selected_raw.
- Position files are references/labels for atom localization, not proof of
  graph-class ground truth.
- Graph classification labels do not yet have real manual labels; later graph
  classification must use weak labels or additional manual graph labels.
- selected image ids: {image_ids}
""",
        encoding="utf-8",
        newline="\n",
    )


def _ara_section(
    timestamp: str, selected_rows: list[dict[str, str]], config: dict[str, Any]
) -> str:
    image_ids = ", ".join(row["image_id"] for row in selected_rows)
    return f"""

## Stage 1 Final Selection - {timestamp}

### Human Review Result
The v2 12 candidate images were manually inspected and all accepted.

### Selected Images
- selected_count: {len(selected_rows)}
- image_ids: {image_ids}
- selected_images_csv: {config["outputs"]["selected_images_csv"]}
- split: {config["manual_acceptance"].get("split", "stage2_all")}

### Copied Data
- images: {config["selected_raw"]["images_dir"]}
- position: {config["selected_raw"]["position_dir"]}
- radius: {config["selected_raw"]["radius_dir"]}
- positionRadius: {config["selected_raw"]["positionRadius_dir"]}

### Interpretation
- selected_images.csv is the formal input for Stage 2.
- position files are atom-localization references/labels.
- graph classification labels do not yet have real manual labels.
- future graph classification must use weak labels first or require additional
  manual graph labels.

### Guardrails
No Stage 2 atom localization, model code, EGNN, ResNet baseline, or training was
performed in this closeout step.
"""


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _bool_text(value: Any) -> str:
    if isinstance(value, str):
        return value.lower()
    return "true" if bool(value) else "false"


def _path_for_csv(path: Path) -> str:
    if not str(path):
        return ""
    return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Finalize manually accepted Stage 1 selection")
    parser.add_argument("--config", required=True, help="Path to configs/*.yaml")
    args = parser.parse_args(argv)
    summary = finalize_selection(args.config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
