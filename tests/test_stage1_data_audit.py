import csv
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _png_chunk(kind, payload):
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def write_rgb_png(path, width, height):
    raw_rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            value = (x * 17 + y * 31) % 256
            row.extend([value, value, value])
        raw_rows.append(bytes(row))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    payload = zlib.compress(b"".join(raw_rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", payload)
        + _png_chunk(b"IEND", b"")
    )


class Stage1DataAuditTests(unittest.TestCase):
    def test_stage1_generates_inventory_manifest_candidates_and_review_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_root = root / "TEM-ImageNet-v1.3"
            image_dir = dataset_root / "image"
            position_dir = dataset_root / "position"
            params_dir = dataset_root / "params"
            radius_dir = dataset_root / "radius"
            for directory in (image_dir, position_dir, params_dir, radius_dir):
                directory.mkdir(parents=True)

            for index in range(1, 17):
                image_id = f"{index:05d}"
                write_rgb_png(image_dir / f"{image_id}.png", 8 + index, 7 + (index % 5))
                if index % 2 == 0:
                    (position_dir / f"{image_id}.csv").write_text("x,y\n1,2\n", encoding="utf-8")
                if index % 3 == 0:
                    (params_dir / f"{image_id}.json").write_text('{"source":"test"}\n', encoding="utf-8")
                if index % 4 == 0:
                    (radius_dir / f"{image_id}.csv").write_text("r\n3\n", encoding="utf-8")

            config_path = root / "stage1.yaml"
            config_path.write_text(
                f"""
seed: 42
dataset:
  root: {dataset_root.as_posix()}
  image_dir: image
  companion_dirs:
    position: position
    params: params
    radius: radius
selection:
  candidate_count: 12
  preview_count: 16
  accepted_extensions:
    - .png
outputs:
  stage1_dir: {(root / "outputs" / "stage1").as_posix()}
  dataset_inventory_csv: {(root / "outputs" / "stage1" / "dataset_inventory.csv").as_posix()}
  manifest_csv: {(root / "outputs" / "stage1" / "manifest.csv").as_posix()}
  selected_images_candidates_csv: {(root / "outputs" / "stage1" / "selected_images_candidates.csv").as_posix()}
  manual_review_template_csv: {(root / "outputs" / "stage1" / "manual_review_template.csv").as_posix()}
  contact_sheet_html: {(root / "outputs" / "stage1" / "contact_sheet.html").as_posix()}
  contact_sheet_png: {(root / "outputs" / "stage1" / "contact_sheet.png").as_posix()}
  thumbnails_dir: {(root / "outputs" / "stage1" / "thumbnails").as_posix()}
ara:
  spec_path: {(root / "ara" / "SPEC.md").as_posix()}
  task_graph_path: {(root / "ara" / "TASK_GRAPH.yaml").as_posix()}
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_dir: {(root / "ara" / "EVIDENCE").as_posix()}
  claims_dir: {(root / "ara" / "CLAIMS").as_posix()}
  skills:
    tem_image_selection: {(root / "ara" / "SKILLS" / "tem-image-selection" / "SKILL.md").as_posix()}
    atom_localization: {(root / "ara" / "SKILLS" / "atom-localization" / "SKILL.md").as_posix()}
    delaunay_graph_construction: {(root / "ara" / "SKILLS" / "delaunay-graph-construction" / "SKILL.md").as_posix()}
    egnn_defect_classification: {(root / "ara" / "SKILLS" / "egnn-defect-classification" / "SKILL.md").as_posix()}
    ara_reproduction_report: {(root / "ara" / "SKILLS" / "ara-reproduction-report" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage1_data_audit import run_stage1

            summary = run_stage1(config_path)

            self.assertEqual(summary["manifest_rows"], 16)
            self.assertEqual(summary["candidate_rows"], 12)
            self.assertTrue(Path(summary["manual_review_template_csv"]).exists())
            self.assertTrue(Path(summary["dataset_inventory_csv"]).exists())
            self.assertTrue(Path(summary["contact_sheet_html"]).exists())
            self.assertTrue(Path(summary["tem_image_selection_skill"]).exists())

            with open(summary["selected_images_candidates_csv"], newline="", encoding="utf-8") as handle:
                candidates = list(csv.DictReader(handle))
            self.assertEqual(len(candidates), 12)
            self.assertTrue(all(row["is_final_selected"] == "false" for row in candidates))
            self.assertGreater(len({row["diversity_size_bin"] for row in candidates}), 1)

            with open(summary["manual_review_template_csv"], newline="", encoding="utf-8") as handle:
                review_rows = list(csv.DictReader(handle))
            self.assertEqual(len(review_rows), 12)
            self.assertIn("reviewer_decision", review_rows[0])
            self.assertIn("reviewer_notes", review_rows[0])


if __name__ == "__main__":
    unittest.main()
