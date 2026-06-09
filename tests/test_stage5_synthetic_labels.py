import csv
import pickle
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_sample(sample_id, *, main=True, rel_coords=None, split="train"):
    if rel_coords is None:
        rel_coords = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]
    n_nodes = len(rel_coords)
    features = [[0.8 for _ in range(9)] for _ in range(n_nodes)]
    coords = [[10.0 + x, 20.0 + y] for x, y in rel_coords]
    return {
        "sample_id": sample_id,
        "image_id": "00001",
        "center_node_id": 1,
        "node_ids": list(range(1, n_nodes + 1)),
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


class Stage5SyntheticLabelsTests(unittest.TestCase):
    def test_builds_synthetic_labels_from_main_samples_and_skips_invalid_line_defects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage4 = root / "outputs" / "stage4"
            stage4_samples = stage4 / "graph_samples"
            stage4_samples.mkdir(parents=True)
            parent_samples = [
                make_sample("main_collinear", main=True, split="train"),
                make_sample(
                    "main_not_collinear",
                    main=True,
                    rel_coords=[[0.0, 0.0], [1.0, 0.2], [-0.8, 0.7]],
                    split="val",
                ),
                make_sample("qa_only", main=False, split="test"),
            ]
            input_pkl = stage4_samples / "graph_samples.pkl"
            with input_pkl.open("wb") as handle:
                pickle.dump(parent_samples, handle)
            meta_csv = stage4_samples / "graph_samples_meta.csv"
            meta_csv.write_text(
                "sample_id,image_id,center_node_id,center_x,center_y,hop,n_nodes,n_edges,"
                "main_train_candidate,label,label_source,split,status\n"
                "main_collinear,00001,1,10,20,2,4,3,true,unknown,none,train,pass\n"
                "main_not_collinear,00001,1,10,20,2,3,3,true,unknown,none,val,pass\n"
                "qa_only,00001,1,10,20,2,4,3,false,unknown,none,test,pass\n",
                encoding="utf-8",
            )
            summary_csv = stage4 / "graph_samples_summary.csv"
            summary_csv.write_text(
                "image_id,n_samples,n_main_train_candidate_samples,mean_sample_nodes,"
                "mean_sample_edges,min_sample_nodes,max_sample_nodes,status,train_candidate\n"
                "00001,3,2,3.666667,3.000000,3,4,pass,true\n",
                encoding="utf-8",
            )
            config = root / "stage5_synthetic_labels.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  graph_samples_pkl: {input_pkl.as_posix()}
  graph_samples_meta_csv: {meta_csv.as_posix()}
  graph_samples_summary_csv: {summary_csv.as_posix()}
outputs:
  synthetic_graph_samples_pkl: {(root / "outputs" / "stage5" / "synthetic_graph_samples.pkl").as_posix()}
  synthetic_labels_csv: {(root / "outputs" / "stage5" / "synthetic_labels.csv").as_posix()}
  synthetic_dataset_summary_csv: {(root / "outputs" / "stage5" / "synthetic_dataset_summary.csv").as_posix()}
  synthetic_examples_html: {(root / "outputs" / "stage5" / "synthetic_examples.html").as_posix()}
  synthetic_examples_png: {(root / "outputs" / "stage5" / "synthetic_examples.png").as_posix()}
  summary_md: {(root / "outputs" / "stage5" / "stage5_summary.md").as_posix()}
synthetic:
  use_main_train_candidate_only: true
  defect_intensity_scale: 0.25
  line_defect_intensity_scale: 0.25
  feature_noise_std: 0.0
  line_min_nodes: 3
  line_angle_tolerance_degrees: 12.0
  examples_count: 6
  qa_summary_examples: 2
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

            from tem_graph_ara.stage5_synthetic_labels import build_synthetic_labels

            result = build_synthetic_labels(config)

            self.assertEqual(result["total_parent_samples"], 2)
            self.assertEqual(result["total_synthetic_samples"], 5)
            self.assertEqual(result["skipped_line_defect_count"], 1)

            with Path(result["synthetic_graph_samples_pkl"]).open("rb") as handle:
                synthetic_samples = pickle.load(handle)
            by_id = {sample["synthetic_sample_id"]: sample for sample in synthetic_samples}
            self.assertIn("main_collinear__normal", by_id)
            self.assertIn("main_collinear__point_defect_like", by_id)
            self.assertIn("main_collinear__line_defect_like", by_id)
            self.assertIn("main_not_collinear__normal", by_id)
            self.assertIn("main_not_collinear__point_defect_like", by_id)
            self.assertNotIn("qa_only__normal", by_id)

            normal = by_id["main_collinear__normal"]
            point = by_id["main_collinear__point_defect_like"]
            line = by_id["main_collinear__line_defect_like"]
            self.assertEqual(normal["label"], "normal")
            self.assertEqual(normal["label_source"], "synthetic_assumed_normal")
            self.assertEqual(normal["synthetic_operation"], "none")
            self.assertEqual(normal["split"], "train")
            self.assertEqual(point["label"], "point_defect_like")
            self.assertEqual(point["label_source"], "synthetic_intensity_depression_single_node")
            self.assertEqual(point["synthetic_nodes"], [0])
            self.assertAlmostEqual(point["features"][0][0], 0.2)
            self.assertEqual(line["label"], "line_defect_like")
            self.assertEqual(line["label_source"], "synthetic_intensity_depression_collinear_nodes")
            self.assertGreaterEqual(len(line["synthetic_nodes"]), 3)
            self.assertEqual(line["split"], "train")

            with Path(result["synthetic_labels_csv"]).open(newline="", encoding="utf-8") as handle:
                label_rows = list(csv.DictReader(handle))
            self.assertEqual(len(label_rows), 5)
            self.assertTrue(all(row["main_train_candidate"] == "true" for row in label_rows))
            self.assertTrue(all("synthetic" in row["label_source"] for row in label_rows))

            with Path(result["synthetic_dataset_summary_csv"]).open(newline="", encoding="utf-8") as handle:
                summary_rows = list(csv.DictReader(handle))
            summary_by_label = {row["label"]: row for row in summary_rows}
            self.assertEqual(summary_by_label["normal"]["n_samples"], "2")
            self.assertEqual(summary_by_label["point_defect_like"]["n_val"], "1")
            self.assertEqual(summary_by_label["line_defect_like"]["n_samples"], "1")
            self.assertEqual(summary_by_label["__dataset__"]["skipped_line_defect_count"], "1")
            self.assertIn("synthetic classification dataset", Path(result["summary_md"]).read_text())
            self.assertIn("Cannot claim", (root / "ara" / "CLAIMS.md").read_text())


if __name__ == "__main__":
    unittest.main()
