import csv
import pickle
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


def write_gray_png(path, width=8, height=8):
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            row.append(x + y * 10)
        rows.append(bytes(row))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    payload = zlib.compress(b"".join(rows))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", payload)
        + _png_chunk(b"IEND", b"")
    )


class Stage4GraphSamplesTests(unittest.TestCase):
    def test_extracts_hop2_samples_with_9d_features_relative_coords_and_unknown_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "data" / "selected_raw" / "images"
            graphs_dir = root / "outputs" / "stage3_corrected" / "graphs"
            stage1_dir = root / "outputs" / "stage1"
            stage3_dir = root / "outputs" / "stage3_corrected"
            images_dir.mkdir(parents=True)
            graphs_dir.mkdir(parents=True)
            stage1_dir.mkdir(parents=True)
            stage3_dir.mkdir(parents=True, exist_ok=True)
            write_gray_png(images_dir / "00001.png")

            selected = stage1_dir / "selected_images.csv"
            selected.write_text(
                "image_id,image_path,width,height,split\n"
                f"00001,{(images_dir / '00001.png').as_posix()},8,8,stage2_all\n",
                encoding="utf-8",
            )
            graph_stats = stage3_dir / "graph_stats.csv"
            graph_stats.write_text(
                "image_id,n_centers_raw,n_nodes,n_removed_out_of_bounds,n_edges_raw,n_edges,"
                "median_nn_distance,edge_threshold,mean_degree,status,train_candidate,notes\n"
                "00001,4,4,0,3,3,1.000000,1.450000,1.500000,pass,true,input_stage2c_corrected_centers\n",
                encoding="utf-8",
            )
            nodes_csv = graphs_dir / "00001_nodes.csv"
            nodes_csv.write_text(
                "image_id,node_id,x,y,radius,degree,source,transform_name\n"
                "00001,1,1.000000,1.000000,1.0,1,tem_imagenet_position_corrected,swapped_yx\n"
                "00001,2,2.000000,1.000000,1.0,2,tem_imagenet_position_corrected,swapped_yx\n"
                "00001,3,3.000000,1.000000,1.0,2,tem_imagenet_position_corrected,swapped_yx\n"
                "00001,4,4.000000,1.000000,1.0,1,tem_imagenet_position_corrected,swapped_yx\n",
                encoding="utf-8",
            )
            edges_csv = graphs_dir / "00001_edges.csv"
            edges_csv.write_text(
                "image_id,edge_id,src,dst,x_src,y_src,x_dst,y_dst,length\n"
                "00001,1,1,2,1,1,2,1,1.0\n"
                "00001,2,2,3,2,1,3,1,1.0\n"
                "00001,3,3,4,3,1,4,1,1.0\n",
                encoding="utf-8",
            )

            config = root / "stage4_graph_samples.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  selected_images_csv: {selected.as_posix()}
  graph_stats_csv: {graph_stats.as_posix()}
  graphs_dir: {graphs_dir.as_posix()}
  images_dir: {images_dir.as_posix()}
outputs:
  graph_samples_dir: {(root / "outputs" / "stage4" / "graph_samples").as_posix()}
  graph_samples_pkl: {(root / "outputs" / "stage4" / "graph_samples" / "graph_samples.pkl").as_posix()}
  graph_samples_meta_csv: {(root / "outputs" / "stage4" / "graph_samples" / "graph_samples_meta.csv").as_posix()}
  graph_samples_summary_csv: {(root / "outputs" / "stage4" / "graph_samples_summary.csv").as_posix()}
  graph_sample_examples_html: {(root / "outputs" / "stage4" / "graph_sample_examples.html").as_posix()}
  graph_sample_examples_png: {(root / "outputs" / "stage4" / "graph_sample_examples.png").as_posix()}
  summary_md: {(root / "outputs" / "stage4" / "stage4_summary.md").as_posix()}
samples:
  hop: 2
  min_sample_nodes: 3
  example_count: 4
  qa_example_count: 0
splits:
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  valid_values:
    - train
    - val
    - test
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_path: {(root / "ara" / "EVIDENCE.md").as_posix()}
  task_graph_path: {(root / "ara" / "TASK_GRAPH.yaml").as_posix()}
  skills:
    delaunay_graph_construction: {(root / "ara" / "SKILLS" / "delaunay-graph-construction" / "SKILL.md").as_posix()}
    egnn_defect_classification: {(root / "ara" / "SKILLS" / "egnn-defect-classification" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage4_graph_samples import extract_graph_samples

            result = extract_graph_samples(config)

            self.assertEqual(result["total_samples"], 4)
            self.assertEqual(result["main_train_candidate_samples"], 4)
            with Path(result["graph_samples_pkl"]).open("rb") as handle:
                samples = pickle.load(handle)
            first = samples[0]
            self.assertEqual(first["sample_id"], "00001_n000001_h2")
            self.assertEqual(first["node_ids"], [1, 2, 3])
            self.assertEqual(len(first["features"]), 3)
            self.assertEqual(len(first["features"][0]), 9)
            self.assertAlmostEqual(first["features"][0][0], 0.0 / 255.0)
            self.assertAlmostEqual(first["features"][0][-1], 22.0 / 255.0)
            self.assertEqual(first["coords"][0], [1.0, 1.0])
            self.assertEqual(first["rel_coords"][1], [1.0, 0.0])
            self.assertEqual(first["center_node_local_index"], 0)
            self.assertEqual(first["edge_index"], [[0, 1], [1, 2]])
            self.assertEqual(first["label"], "unknown")
            self.assertEqual(first["label_source"], "none")
            self.assertEqual(first["split"], "train")
            self.assertTrue(first["main_train_candidate"])

            with Path(result["graph_samples_meta_csv"]).open(newline="", encoding="utf-8") as handle:
                meta_rows = list(csv.DictReader(handle))
            self.assertEqual(len(meta_rows), 4)
            self.assertEqual(meta_rows[0]["main_train_candidate"], "true")
            self.assertEqual(meta_rows[0]["label"], "unknown")
            self.assertEqual(meta_rows[0]["status"], "pass")

            with Path(result["graph_samples_summary_csv"]).open(newline="", encoding="utf-8") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual(summary_rows[0]["image_id"], "00001")
            self.assertEqual(summary_rows[0]["n_samples"], "4")
            self.assertEqual(summary_rows[0]["train_candidate"], "true")
            self.assertIn("label=unknown", Path(result["summary_md"]).read_text())


if __name__ == "__main__":
    unittest.main()
