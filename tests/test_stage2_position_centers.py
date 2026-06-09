import csv
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _png_chunk(kind, payload):
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def write_gray_png(path, width, height):
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            row.append((x * 9 + y * 13) % 256)
        rows.append(bytes(row))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    payload = zlib.compress(b"".join(rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", payload)
        + _png_chunk(b"IEND", b"")
    )


class Stage2PositionCentersTests(unittest.TestCase):
    def test_prepare_position_centers_writes_centers_summary_and_overlay_with_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "data" / "selected_raw" / "images"
            position = root / "data" / "selected_raw" / "position"
            radius = root / "data" / "selected_raw" / "radius"
            position_radius = root / "data" / "selected_raw" / "positionRadius"
            for directory in (images, position, radius, position_radius):
                directory.mkdir(parents=True)

            write_gray_png(images / "00001.png", 16, 12)
            (position / "00001.txt").write_text("1 2\n3 4\n99 4\n", encoding="utf-8")
            (radius / "00001.txt").write_text("2.5\n", encoding="utf-8")
            (position_radius / "00001.txt").write_text(
                "1 2 1.5\n3 4 1.5\n99 4 1.5\n",
                encoding="utf-8",
            )

            selected = root / "outputs" / "stage1" / "selected_images.csv"
            selected.parent.mkdir(parents=True)
            with selected.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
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
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "image_id": "00001",
                        "image_path": (images / "00001.png").as_posix(),
                        "position_path": (position / "00001.txt").as_posix(),
                        "radius_path": (radius / "00001.txt").as_posix(),
                        "position_radius_path": (position_radius / "00001.txt").as_posix(),
                        "width": "16",
                        "height": "12",
                        "split": "stage2_all",
                        "reviewer_decision": "accept",
                        "include_in_stage2": "true",
                        "use_for_localization": "true",
                        "use_for_graph": "true",
                        "comment": "accepted",
                    }
                )

            config = root / "stage2.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  selected_images_csv: {selected.as_posix()}
  images_dir: {images.as_posix()}
  position_dir: {position.as_posix()}
  radius_dir: {radius.as_posix()}
  positionRadius_dir: {position_radius.as_posix()}
outputs:
  centers_dir: {(root / "outputs" / "stage2" / "position_centers").as_posix()}
  overlays_dir: {(root / "outputs" / "stage2" / "position_overlays").as_posix()}
  summary_csv: {(root / "outputs" / "stage2" / "position_centers_summary.csv").as_posix()}
  qa_md: {(root / "outputs" / "stage2" / "stage2_position_qa.md").as_posix()}
qa:
  min_centers: 2
  warn_oob_fraction: 0.0
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_path: {(root / "ara" / "EVIDENCE.md").as_posix()}
  task_graph_path: {(root / "ara" / "TASK_GRAPH.yaml").as_posix()}
  skills:
    atom_localization: {(root / "ara" / "SKILLS" / "atom-localization" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage2_position_centers import prepare_position_centers

            summary = prepare_position_centers(config)

            self.assertEqual(summary["processed_images"], 1)
            centers_csv = Path(summary["centers_files"][0])
            self.assertTrue(centers_csv.exists())
            with centers_csv.open(newline="", encoding="utf-8") as handle:
                centers = list(csv.DictReader(handle))
            self.assertEqual(len(centers), 3)
            self.assertEqual(centers[0]["source"], "tem_imagenet_position")
            self.assertEqual(centers[0]["radius"], "1.500000")

            with Path(summary["summary_csv"]).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["n_centers"], "3")
            self.assertEqual(rows[0]["has_radius"], "true")
            self.assertEqual(rows[0]["has_position_radius"], "true")
            self.assertIn("warning", rows[0]["qa_status"])

            overlay = Path(summary["overlay_files"][0])
            self.assertTrue(overlay.exists())
            self.assertEqual(overlay.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertTrue(Path(summary["qa_md"]).exists())


if __name__ == "__main__":
    unittest.main()
