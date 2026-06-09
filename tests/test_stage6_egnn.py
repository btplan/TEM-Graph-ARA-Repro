import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_synthetic_sample(sample_id, label, split, offset=0.0):
    return {
        "synthetic_sample_id": sample_id,
        "synthetic_parent_sample_id": sample_id.rsplit("__", 1)[0],
        "image_id": "00001",
        "center_node_id": 1,
        "node_ids": [1, 2, 3],
        "features": [
            [0.2 + offset for _ in range(9)],
            [0.4 + offset for _ in range(9)],
            [0.6 + offset for _ in range(9)],
        ],
        "coords": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        "rel_coords": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        "edge_index": [[0, 1], [1, 2]],
        "center_node_local_index": 0,
        "label": label,
        "label_source": "synthetic_test",
        "split": split,
        "main_train_candidate": True,
        "synthetic_operation": "test",
        "synthetic_nodes": [],
    }


class Stage6EGNNTests(unittest.TestCase):
    def test_collate_model_forward_and_short_training_write_expected_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = []
            labels = ["normal", "point_defect_like", "line_defect_like"]
            for split in ("train", "val", "test"):
                for index, label in enumerate(labels):
                    samples.append(
                        make_synthetic_sample(
                            f"{split}_{label}__{index}",
                            label,
                            split,
                            offset=0.05 * index,
                        )
                    )
            input_pkl = root / "synthetic_graph_samples.pkl"
            with input_pkl.open("wb") as handle:
                pickle.dump(samples, handle)

            config = root / "stage6_egnn_train.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  synthetic_graph_samples_pkl: {input_pkl.as_posix()}
outputs:
  stage6_dir: {(root / "outputs" / "stage6").as_posix()}
  ablation_summary_csv: {(root / "outputs" / "stage6" / "egnn_ablation_summary.csv").as_posix()}
  training_curves_png: {(root / "outputs" / "stage6" / "egnn_training_curves.png").as_posix()}
  ablation_barplot_png: {(root / "outputs" / "stage6" / "egnn_ablation_barplot.png").as_posix()}
  summary_md: {(root / "outputs" / "stage6" / "stage6_summary.md").as_posix()}
model:
  input_dim: 9
  hidden_dim: 6
  n_layers: 2
  num_classes: 3
training:
  batch_size: 3
  max_epochs: 2
  early_stopping_patience: 2
  learning_rate: 0.001
  weight_decay: 0.0
  device: cpu
labels:
  class_names:
    - normal
    - point_defect_like
    - line_defect_like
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

            from tem_graph_ara.stage6_egnn import EGNNClassifier, collate_graphs
            from tem_graph_ara.stage6_train_egnn import train_from_config

            batch = collate_graphs(samples[:2], {"normal": 0, "point_defect_like": 1, "line_defect_like": 2})
            self.assertEqual(tuple(batch["node_features"].shape), (6, 9))
            self.assertEqual(tuple(batch["rel_coords"].shape), (6, 2))
            self.assertEqual(tuple(batch["edge_index"].shape), (2, 4))
            self.assertEqual(tuple(batch["graph_batch_index"].shape), (6,))

            model_with = EGNNClassifier(input_dim=9, hidden_dim=6, n_layers=2, num_classes=3, use_coords=True)
            model_without = EGNNClassifier(input_dim=9, hidden_dim=6, n_layers=2, num_classes=3, use_coords=False)
            self.assertEqual(tuple(model_with(batch).shape), (2, 3))
            self.assertEqual(tuple(model_without(batch).shape), (2, 3))

            result = train_from_config(config, use_coords=True)

            self.assertEqual(result["model_name"], "egnn_with_coords")
            self.assertTrue(Path(result["best_model_path"]).exists())
            self.assertTrue(Path(result["train_log_csv"]).exists())
            self.assertTrue(Path(result["metrics_json"]).exists())
            self.assertTrue(Path(result["confusion_matrix_png"]).exists())
            metrics = json.loads(Path(result["metrics_json"]).read_text())
            self.assertIn("test", metrics)
            self.assertIn("macro_f1", metrics["test"])
            self.assertEqual(metrics["label_policy"]["dataset"], "synthetic")


if __name__ == "__main__":
    unittest.main()
