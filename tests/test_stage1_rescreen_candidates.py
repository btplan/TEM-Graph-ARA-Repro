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


def write_gray_png(path, pixels):
    height = len(pixels)
    width = len(pixels[0])
    raw_rows = [bytes([0]) + bytes(row) for row in pixels]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    payload = zlib.compress(b"".join(raw_rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", payload)
        + _png_chunk(b"IEND", b"")
    )


def good_atom_image(size=32):
    pixels = [[8 for _ in range(size)] for _ in range(size)]
    points = [(8, 8), (16, 8), (24, 8), (8, 16), (16, 16), (24, 16), (8, 24), (16, 24)]
    for cx, cy in points:
        for y in range(max(0, cy - 2), min(size, cy + 3)):
            for x in range(max(0, cx - 2), min(size, cx + 3)):
                distance = abs(x - cx) + abs(y - cy)
                pixels[y][x] = max(pixels[y][x], 220 - distance * 35)
    return pixels, points


def noisy_texture(size=32):
    pixels = []
    for y in range(size):
        row = []
        for x in range(size):
            row.append((x * 37 + y * 53 + (x * y) * 11) % 256)
        pixels.append(row)
    return pixels


class Stage1RescreenCandidatesTests(unittest.TestCase):
    def test_rescreen_writes_v2_candidates_and_position_overlay_without_final_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "TEM-ImageNet-v1.3"
            image_dir = dataset / "image"
            position_dir = dataset / "position"
            radius_dir = dataset / "radius"
            position_radius_dir = dataset / "positionRadius"
            for directory in (image_dir, position_dir, radius_dir, position_radius_dir):
                directory.mkdir(parents=True)

            good_pixels, points = good_atom_image()
            for idx in range(1, 5):
                image_id = f"{idx:05d}"
                write_gray_png(image_dir / f"{image_id}.png", good_pixels)
                position_dir.joinpath(f"{image_id}.txt").write_text(
                    "\n".join(f"{x} {y}" for x, y in points) + "\n",
                    encoding="utf-8",
                )
                radius_dir.joinpath(f"{image_id}.txt").write_text("3\n", encoding="utf-8")
                position_radius_dir.joinpath(f"{image_id}.txt").write_text(
                    "\n".join(f"{x} {y} 3" for x, y in points) + "\n",
                    encoding="utf-8",
                )

            for idx in range(5, 8):
                image_id = f"{idx:05d}"
                write_gray_png(image_dir / f"{image_id}.png", noisy_texture())
                position_dir.joinpath(f"{image_id}.txt").write_text(
                    "\n".join(f"{x} {y}" for x, y in points) + "\n",
                    encoding="utf-8",
                )
                radius_dir.joinpath(f"{image_id}.txt").write_text("3\n", encoding="utf-8")
                position_radius_dir.joinpath(f"{image_id}.txt").write_text(
                    "\n".join(f"{x} {y} 3" for x, y in points) + "\n",
                    encoding="utf-8",
                )

            config = root / "stage1_v2.yaml"
            config.write_text(
                f"""
seed: 42
dataset:
  root: {dataset.as_posix()}
  image_dir: image
  companion_dirs:
    position: position
    radius: radius
    positionRadius: positionRadius
selection:
  candidate_count: 3
  min_position_points: 6
  min_image_size_bytes: 0
  max_image_size_bytes: 999999
  max_quality_scored_images: 7
  max_overlay_points: 20
outputs:
  stage1_dir: {(root / "outputs" / "stage1").as_posix()}
  manifest_csv: {(root / "outputs" / "stage1" / "manifest.csv").as_posix()}
  selected_images_candidates_csv: {(root / "outputs" / "stage1" / "selected_images_candidates_v2.csv").as_posix()}
  manual_review_template_csv: {(root / "outputs" / "stage1" / "manual_review_template_v2.csv").as_posix()}
  contact_sheet_html: {(root / "outputs" / "stage1" / "contact_sheet_v2.html").as_posix()}
  position_overlay_contact_sheet_html: {(root / "outputs" / "stage1" / "position_overlay_contact_sheet_v2.html").as_posix()}
  quality_scores_csv: {(root / "outputs" / "stage1" / "candidate_quality_scores_v2.csv").as_posix()}
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  skills:
    tem_image_selection: {(root / "ara" / "SKILLS" / "tem-image-selection" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage1_rescreen_candidates import run_rescreen

            summary = run_rescreen(config)

            self.assertEqual(summary["candidate_rows"], 3)
            self.assertTrue(Path(summary["position_overlay_contact_sheet_html"]).exists())
            self.assertFalse((root / "selected_images.csv").exists())

            with open(summary["selected_images_candidates_csv"], newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(row["is_final_selected"] == "false" for row in rows))
            self.assertTrue(all(row["manual_review_required"] == "true" for row in rows))
            self.assertTrue(all(row["image_id"] in {"00001", "00002", "00003", "00004"} for row in rows))

            overlay = Path(summary["position_overlay_contact_sheet_html"]).read_text(encoding="utf-8")
            self.assertIn("<svg", overlay)
            self.assertIn("<circle", overlay)
            self.assertIn("position overlay", overlay)


if __name__ == "__main__":
    unittest.main()
