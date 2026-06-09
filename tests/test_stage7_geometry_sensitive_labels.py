import csv
import pickle
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_parent(sample_id, *, main=True, rel_coords=None, split="train"):
    if rel_coords is None:
        rel_coords = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]
    features = [[0.3 + index * 0.1 for _ in range(9)] for index in range(len(rel_coords))]
    coords = [[10.0 + x * 4.0, 20.0 + y * 4.0] for x, y in rel_coords]
    return {
        "sample_id": sample_id,
        "image_id": "00001",
        "center_node_id": 1,
        "node_ids": list(range(1, len(rel_coords) + 1)),
        "features": features,
        "coords": coords,
        "rel_coords": rel_coords,
        "edge_index": [[0, 1, 2], [1, 2, 3]],
        "center_node_local_index": 0,
        "label": "unknown",
        "label_source": "none",
        "split": split,
        "main_train_candidate": main,
    }


class Stage7GeometrySensitiveLabelsTests(unittest.TestCase):
    def test_builds_geometry_labels_without_changing_features_or_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage4_dir = root / "outputs" / "stage4" / "graph_samples"
            stage4_dir.mkdir(parents=True)
            samples = [
                make_parent("main_collinear", main=True, split="train"),
                make_parent(
                    "main_not_collinear",
                    main=True,
                    rel_coords=[[0.0, 0.0], [1.0, 0.25], [-0.6, 0.9]],
                    split="val",
                ),
                make_parent("qa_only", main=False, split="test"),
            ]
            pkl_path = stage4_dir / "graph_samples.pkl"
            with pkl_path.open("wb") as handle:
                pickle.dump(samples, handle)
            meta_csv = stage4_dir / "graph_samples_meta.csv"
            meta_csv.write_text(
                "sample_id,image_id,center_node_id,center_x,center_y,hop,n_nodes,n_edges,"
                "main_train_candidate,label,label_source,split,status\n",
                encoding="utf-8",
            )
            graph_stats = root / "outputs" / "stage3_corrected" / "graph_stats.csv"
            graph_stats.parent.mkdir(parents=True)
            graph_stats.write_text(
                "image_id,n_centers_raw,n_nodes,n_removed_out_of_bounds,n_edges_raw,n_edges,"
                "median_nn_distance,edge_threshold,mean_degree,status,train_candidate,notes\n"
                "00001,4,4,0,3,3,4.000000,5.800000,1.5,pass,true,input\n",
                encoding="utf-8",
            )
            config = root / "stage7_geometry.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  graph_samples_pkl: {pkl_path.as_posix()}
  graph_samples_meta_csv: {meta_csv.as_posix()}
  graph_stats_csv: {graph_stats.as_posix()}
outputs:
  geometry_graph_samples_pkl: {(root / "outputs" / "stage7_geometry" / "geometry_graph_samples.pkl").as_posix()}
  geometry_labels_csv: {(root / "outputs" / "stage7_geometry" / "geometry_labels.csv").as_posix()}
  geometry_dataset_summary_csv: {(root / "outputs" / "stage7_geometry" / "geometry_dataset_summary.csv").as_posix()}
  geometry_examples_html: {(root / "outputs" / "stage7_geometry" / "geometry_examples.html").as_posix()}
  geometry_examples_png: {(root / "outputs" / "stage7_geometry" / "geometry_examples.png").as_posix()}
  summary_md: {(root / "outputs" / "stage7_geometry" / "stage7_geometry_summary.md").as_posix()}
geometry:
  distortion_scale: 0.35
  line_shift_scale: 0.25
  line_min_nodes: 3
  line_angle_tolerance_degrees: 12.0
  examples_count: 6
  feature_check_examples: 10
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_path: {(root / "ara" / "EVIDENCE.md").as_posix()}
  task_graph_path: {(root / "ara" / "TASK_GRAPH.yaml").as_posix()}
  claims_path: {(root / "ara" / "CLAIMS.md").as_posix()}
  skills:
    egnn_defect_classification: {(root / "ara" / "SKILLS" / "egnn-defect-classification" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage7_geometry_sensitive_labels import (
                build_geometry_sensitive_labels,
            )

            result = build_geometry_sensitive_labels(config)

            self.assertEqual(result["total_parent_samples"], 2)
            self.assertEqual(result["total_geometry_samples"], 5)
            self.assertEqual(result["skipped_line_distortion_count"], 1)
            self.assertTrue(result["feature_unchanged_check_pass"])

            with Path(result["geometry_graph_samples_pkl"]).open("rb") as handle:
                geometry_samples = pickle.load(handle)
            by_id = {sample["geometry_sample_id"]: sample for sample in geometry_samples}
            self.assertIn("main_collinear__geometry_normal", by_id)
            self.assertIn("main_collinear__point_distortion_like", by_id)
            self.assertIn("main_collinear__line_distortion_like", by_id)
            self.assertIn("main_not_collinear__geometry_normal", by_id)
            self.assertIn("main_not_collinear__point_distortion_like", by_id)
            self.assertNotIn("qa_only__geometry_normal", by_id)

            parent = samples[0]
            normal = by_id["main_collinear__geometry_normal"]
            point = by_id["main_collinear__point_distortion_like"]
            line = by_id["main_collinear__line_distortion_like"]
            self.assertEqual(normal["features"], parent["features"])
            self.assertEqual(point["features"], parent["features"])
            self.assertEqual(line["features"], parent["features"])
            self.assertEqual(point["edge_index"], parent["edge_index"])
            self.assertEqual(line["edge_index"], parent["edge_index"])
            self.assertNotEqual(point["rel_coords"], parent["rel_coords"])
            self.assertNotEqual(line["rel_coords"], parent["rel_coords"])
            self.assertEqual(point["label_source"], "synthetic_geometry_single_node_displacement")
            self.assertEqual(line["label_source"], "synthetic_geometry_collinear_node_distortion")
            self.assertEqual(point["split"], "train")

            with Path(result["geometry_labels_csv"]).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(row["label_source"].startswith("synthetic_geometry_") for row in rows))

            with Path(result["geometry_dataset_summary_csv"]).open(newline="", encoding="utf-8") as handle:
                summary_rows = {row["label"]: row for row in csv.DictReader(handle)}
            self.assertEqual(summary_rows["geometry_normal"]["n_samples"], "2")
            self.assertEqual(summary_rows["__dataset__"]["feature_unchanged_check_pass"], "true")
            self.assertIn("geometry-sensitive synthetic task", Path(result["summary_md"]).read_text())
            self.assertIn("geometry-sensitive synthetic dataset", (root / "ara" / "CLAIMS.md").read_text())


if __name__ == "__main__":
    unittest.main()
