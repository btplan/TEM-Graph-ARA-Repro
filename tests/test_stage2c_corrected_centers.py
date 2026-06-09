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


def write_gray_png(path, width=16, height=12):
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            row.append((x * 11 + y * 7) % 256)
        rows.append(bytes(row))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    payload = zlib.compress(b"".join(rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", payload)
        + _png_chunk(b"IEND", b"")
    )


class Stage2cCorrectedCentersTests(unittest.TestCase):
    def test_prepare_corrected_centers_uses_uniform_swapped_yx_without_minus1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "data" / "selected_raw" / "images"
            position = root / "data" / "selected_raw" / "position"
            radius = root / "data" / "selected_raw" / "radius"
            position_radius = root / "data" / "selected_raw" / "positionRadius"
            for directory in (images, position, radius, position_radius):
                directory.mkdir(parents=True)

            write_gray_png(images / "00001.png")
            (position / "00001.txt").write_text("4 9\n5 10\n", encoding="utf-8")
            (radius / "00001.txt").write_text("3.0\n", encoding="utf-8")
            (position_radius / "00001.txt").write_text(
                "4 9 1.5\n5 10 2.5\n", encoding="utf-8"
            )

            selected = root / "outputs" / "stage1" / "selected_images.csv"
            selected.parent.mkdir(parents=True)
            selected.write_text(
                "image_id,image_path,position_path,radius_path,position_radius_path,width,height\n"
                f"00001,{(images / '00001.png').as_posix()},"
                f"{(position / '00001.txt').as_posix()},"
                f"{(radius / '00001.txt').as_posix()},"
                f"{(position_radius / '00001.txt').as_posix()},16,12\n",
                encoding="utf-8",
            )

            config = root / "stage2c.yaml"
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
  corrected_centers_dir: {(root / "outputs" / "stage2c" / "corrected_centers").as_posix()}
  corrected_overlays_dir: {(root / "outputs" / "stage2c" / "corrected_overlays").as_posix()}
  corrected_summary_csv: {(root / "outputs" / "stage2c" / "corrected_centers_summary.csv").as_posix()}
  summary_md: {(root / "outputs" / "stage2c" / "stage2c_summary.md").as_posix()}
transform:
  name: swapped_yx
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_path: {(root / "ara" / "EVIDENCE.md").as_posix()}
  task_graph_path: {(root / "ara" / "TASK_GRAPH.yaml").as_posix()}
  skills:
    atom_localization: {(root / "ara" / "SKILLS" / "atom-localization" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage2c_corrected_centers import prepare_corrected_centers

            summary = prepare_corrected_centers(config)

            self.assertEqual(summary["processed_images"], 1)
            centers_csv = Path(summary["centers_files"][0])
            self.assertTrue(centers_csv.exists())
            with centers_csv.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["x"], "9.000000")
            self.assertEqual(rows[0]["y"], "4.000000")
            self.assertEqual(rows[0]["radius"], "1.500000")
            self.assertEqual(rows[0]["source"], "tem_imagenet_position_corrected")
            self.assertEqual(rows[0]["transform_name"], "swapped_yx")

            self.assertTrue(Path(summary["summary_csv"]).exists())
            self.assertTrue(Path(summary["summary_md"]).exists())
            self.assertIn(
                "Stage 2 original raw_xy parsing is incorrect",
                Path(summary["summary_md"]).read_text(encoding="utf-8"),
            )
            overlay = Path(summary["overlay_files"][0])
            self.assertEqual(overlay.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
