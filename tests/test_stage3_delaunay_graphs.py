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
            row.append((x * 5 + y * 7) % 256)
        rows.append(bytes(row))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    payload = zlib.compress(b"".join(rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", payload)
        + _png_chunk(b"IEND", b"")
    )


class Stage3DelaunayGraphsTests(unittest.TestCase):
    def test_build_graph_filters_oob_writes_nodes_edges_stats_and_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "data" / "selected_raw" / "images"
            centers_dir = root / "outputs" / "stage2" / "position_centers"
            images.mkdir(parents=True)
            centers_dir.mkdir(parents=True)
            write_gray_png(images / "00001.png", 64, 64)

            selected = root / "outputs" / "stage1" / "selected_images.csv"
            selected.parent.mkdir(parents=True)
            with selected.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_id", "image_path", "width", "height"])
                writer.writeheader()
                writer.writerow(
                    {
                        "image_id": "00001",
                        "image_path": (images / "00001.png").as_posix(),
                        "width": "64",
                        "height": "64",
                    }
                )

            centers = centers_dir / "00001_centers.csv"
            with centers.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=["image_id", "atom_id", "x", "y", "radius", "source"]
                )
                writer.writeheader()
                atom_id = 1
                for y in (10, 20, 30, 40):
                    for x in (10, 20, 30, 40):
                        writer.writerow(
                            {
                                "image_id": "00001",
                                "atom_id": atom_id,
                                "x": x,
                                "y": y,
                                "radius": "2.0",
                                "source": "tem_imagenet_position",
                            }
                        )
                        atom_id += 1
                writer.writerow(
                    {
                        "image_id": "00001",
                        "atom_id": atom_id,
                        "x": 100,
                        "y": 100,
                        "radius": "2.0",
                        "source": "tem_imagenet_position",
                    }
                )

            config = root / "stage3.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  selected_images_csv: {selected.as_posix()}
  centers_dir: {centers_dir.as_posix()}
  images_dir: {images.as_posix()}
outputs:
  graphs_dir: {(root / "outputs" / "stage3" / "graphs").as_posix()}
  overlays_dir: {(root / "outputs" / "stage3" / "graph_overlays").as_posix()}
  graph_stats_csv: {(root / "outputs" / "stage3" / "graph_stats.csv").as_posix()}
  summary_md: {(root / "outputs" / "stage3" / "stage3_summary.md").as_posix()}
graph:
  edge_ratio: 1.45
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_path: {(root / "ara" / "EVIDENCE.md").as_posix()}
  task_graph_path: {(root / "ara" / "TASK_GRAPH.yaml").as_posix()}
  skills:
    delaunay_graph_construction: {(root / "ara" / "SKILLS" / "delaunay-graph-construction" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage3_delaunay_graphs import build_delaunay_graphs

            summary = build_delaunay_graphs(config)

            self.assertEqual(summary["processed_images"], 1)
            nodes_csv = root / "outputs" / "stage3" / "graphs" / "00001_nodes.csv"
            edges_csv = root / "outputs" / "stage3" / "graphs" / "00001_edges.csv"
            overlay_png = root / "outputs" / "stage3" / "graph_overlays" / "00001_graph_overlay.png"
            self.assertTrue(nodes_csv.exists())
            self.assertTrue(edges_csv.exists())
            self.assertTrue(overlay_png.exists())
            self.assertEqual(overlay_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            with nodes_csv.open(newline="", encoding="utf-8") as handle:
                nodes = list(csv.DictReader(handle))
            self.assertEqual(len(nodes), 16)
            self.assertTrue(all(row["source"] == "tem_imagenet_position" for row in nodes))

            with edges_csv.open(newline="", encoding="utf-8") as handle:
                edges = list(csv.DictReader(handle))

            with Path(summary["graph_stats_csv"]).open(newline="", encoding="utf-8") as handle:
                stats = list(csv.DictReader(handle))
            self.assertEqual(summary["successful_graphs"], 1, stats)
            self.assertGreater(len(edges), 0, stats)
            self.assertEqual(stats[0]["n_centers_raw"], "17")
            self.assertEqual(stats[0]["n_removed_out_of_bounds"], "1")
            self.assertEqual(stats[0]["n_nodes"], "16")
            self.assertEqual(stats[0]["status"], "small_graph")
            self.assertEqual(stats[0]["train_candidate"], "false")


if __name__ == "__main__":
    unittest.main()
