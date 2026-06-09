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


def write_spot_png(path, width=32, height=32):
    pixels = [[8 for _ in range(width)] for _ in range(height)]
    for cx, cy in ((8, 8), (16, 8), (8, 16), (16, 16)):
        for y in range(cy - 1, cy + 2):
            for x in range(cx - 1, cx + 2):
                pixels[y][x] = 240
    rows = [bytes([0]) + bytes(row) for row in pixels]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    payload = zlib.compress(b"".join(rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", payload)
        + _png_chunk(b"IEND", b"")
    )


class Stage2bPositionAlignmentTests(unittest.TestCase):
    def test_alignment_diagnostic_scores_transforms_and_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "data" / "selected_raw" / "images"
            position_dir = root / "data" / "selected_raw" / "position"
            position_radius_dir = root / "data" / "selected_raw" / "positionRadius"
            centers_dir = root / "outputs" / "stage2" / "position_centers"
            for directory in (image_dir, position_dir, position_radius_dir, centers_dir):
                directory.mkdir(parents=True)
            write_spot_png(image_dir / "00001.png")
            position_dir.joinpath("00001.txt").write_text(
                "8 8\n16 8\n8 16\n16 16\n",
                encoding="utf-8",
            )
            position_radius_dir.joinpath("00001.txt").write_text(
                "8 8 2\n16 8 2\n8 16 2\n16 16 2\n",
                encoding="utf-8",
            )
            centers_dir.joinpath("00001_centers.csv").write_text(
                "image_id,atom_id,x,y,radius,source\n"
                "00001,1,8,8,2,tem_imagenet_position\n"
                "00001,2,16,8,2,tem_imagenet_position\n"
                "00001,3,8,16,2,tem_imagenet_position\n"
                "00001,4,16,16,2,tem_imagenet_position\n",
                encoding="utf-8",
            )

            selected = root / "outputs" / "stage1" / "selected_images.csv"
            selected.parent.mkdir(parents=True)
            selected.write_text(
                "image_id,image_path,position_path,position_radius_path,width,height\n"
                f"00001,{(image_dir / '00001.png').as_posix()},"
                f"{(position_dir / '00001.txt').as_posix()},"
                f"{(position_radius_dir / '00001.txt').as_posix()},32,32\n",
                encoding="utf-8",
            )

            config = root / "stage2b.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  selected_images_csv: {selected.as_posix()}
  images_dir: {image_dir.as_posix()}
  position_dir: {position_dir.as_posix()}
  positionRadius_dir: {position_radius_dir.as_posix()}
  centers_dir: {centers_dir.as_posix()}
outputs:
  overlays_dir: {(root / "outputs" / "stage2b" / "alignment_overlays").as_posix()}
  alignment_scores_csv: {(root / "outputs" / "stage2b" / "alignment_scores.csv").as_posix()}
  position_file_preview_csv: {(root / "outputs" / "stage2b" / "position_file_preview.csv").as_posix()}
  report_md: {(root / "outputs" / "stage2b" / "stage2b_alignment_report.md").as_posix()}
diagnostic:
  local_radius: 2
  random_points: 8
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_path: {(root / "ara" / "EVIDENCE.md").as_posix()}
  task_graph_path: {(root / "ara" / "TASK_GRAPH.yaml").as_posix()}
  skills:
    atom_localization: {(root / "ara" / "SKILLS" / "atom-localization" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage2b_position_alignment import run_alignment_diagnostic

            summary = run_alignment_diagnostic(config)

            self.assertEqual(summary["processed_images"], 1)
            self.assertTrue(Path(summary["alignment_scores_csv"]).exists())
            self.assertTrue(Path(summary["position_file_preview_csv"]).exists())
            self.assertTrue(Path(summary["report_md"]).exists())
            self.assertTrue((root / "outputs" / "stage2b" / "alignment_overlays" / "00001_alignment_compare.html").exists())
            self.assertTrue((root / "outputs" / "stage2b" / "alignment_overlays" / "00001_alignment_compare.png").exists())

            with Path(summary["alignment_scores_csv"]).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 8)
            raw = next(row for row in rows if row["transform_name"] == "raw_xy")
            self.assertEqual(raw["n_points"], "4")
            self.assertEqual(raw["n_in_bounds"], "4")
            self.assertGreater(float(raw["score_bright"]), 100.0)

            with Path(summary["position_file_preview_csv"]).open(newline="", encoding="utf-8") as handle:
                preview = list(csv.DictReader(handle))
            self.assertEqual(preview[0]["image_id"], "00001")
            self.assertEqual(preview[0]["n_values"], "2")


if __name__ == "__main__":
    unittest.main()
