import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_geometry_sample(parent_id, suffix, label, split, rel_shift=0.0):
    coords = [[0.0 + rel_shift, 0.0], [1.0 + rel_shift, 0.0], [0.0 + rel_shift, 1.0]]
    return {
        "geometry_sample_id": f"{parent_id}__{suffix}",
        "geometry_parent_sample_id": parent_id,
        "image_id": "00001",
        "center_node_id": 1,
        "node_ids": [1, 2, 3],
        "features": [
            [0.3 for _ in range(9)],
            [0.5 for _ in range(9)],
            [0.7 for _ in range(9)],
        ],
        "coords": coords,
        "rel_coords": coords,
        "edge_index": [[0, 1], [1, 2]],
        "center_node_local_index": 0,
        "label": label,
        "label_source": f"synthetic_geometry_{suffix}",
        "split": split,
        "main_train_candidate": True,
        "synthetic_operation": suffix,
        "synthetic_nodes": [0] if suffix != "geometry_normal" else [],
    }


class Stage8GeometryEGNNTests(unittest.TestCase):
    def test_trains_geometry_egnn_and_writes_stage8_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = ["geometry_normal", "point_distortion_like", "line_distortion_like"]
            samples = []
            for split in ("train", "val", "test"):
                for parent_index in range(2):
                    parent_id = f"{split}_parent_{parent_index}"
                    for label_index, label in enumerate(labels):
                        suffix = label
                        samples.append(
                            make_geometry_sample(
                                parent_id,
                                suffix,
                                label,
                                split,
                                rel_shift=0.1 * label_index,
                            )
                        )
            input_pkl = root / "geometry_graph_samples.pkl"
            with input_pkl.open("wb") as handle:
                pickle.dump(samples, handle)

            config = root / "stage8_geometry_egnn_train.yaml"
            stage8_dir = root / "outputs" / "stage8_geometry_egnn"
            config.write_text(
                f"""
seed: 42
inputs:
  geometry_graph_samples_pkl: {input_pkl.as_posix()}
outputs:
  stage8_dir: {stage8_dir.as_posix()}
  ablation_summary_csv: {(stage8_dir / "geometry_egnn_ablation_summary.csv").as_posix()}
  training_curves_png: {(stage8_dir / "geometry_egnn_training_curves.png").as_posix()}
  ablation_barplot_png: {(stage8_dir / "geometry_egnn_ablation_barplot.png").as_posix()}
  summary_md: {(stage8_dir / "stage8_geometry_egnn_summary.md").as_posix()}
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
    - geometry_normal
    - point_distortion_like
    - line_distortion_like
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

            from tem_graph_ara.stage8_geometry_train_egnn import train_geometry_from_config

            with_result = train_geometry_from_config(config, use_coords=True)
            without_result = train_geometry_from_config(config, use_coords=False)

            self.assertEqual(with_result["model_name"], "egnn_with_coords")
            self.assertEqual(without_result["model_name"], "egnn_without_coords")
            self.assertTrue(Path(with_result["best_model_path"]).exists())
            self.assertTrue(Path(without_result["best_model_path"]).exists())
            self.assertTrue((stage8_dir / "geometry_egnn_training_curves.png").exists())
            self.assertTrue((stage8_dir / "geometry_egnn_ablation_barplot.png").exists())

            summary_rows = (stage8_dir / "geometry_egnn_ablation_summary.csv").read_text(encoding="utf-8")
            self.assertIn("geometry_normal_f1", summary_rows)
            self.assertIn("point_distortion_like_f1", summary_rows)
            self.assertIn("line_distortion_like_f1", summary_rows)

            metrics = json.loads(Path(with_result["metrics_json"]).read_text(encoding="utf-8"))
            self.assertEqual(metrics["label_policy"]["dataset"], "geometry_sensitive_synthetic")
            self.assertIn("synthetic_geometry", "|".join(metrics["test"]["label_sources"]))

            summary_md = (stage8_dir / "stage8_geometry_egnn_summary.md").read_text(encoding="utf-8")
            self.assertIn("Stage 7 geometry-sensitive synthetic dataset", summary_md)
            self.assertIn("without_coords still uses edge_index topology", summary_md)
            claims = (root / "ara" / "CLAIMS.md").read_text(encoding="utf-8")
            self.assertIn("geometry-sensitive synthetic task", claims)


if __name__ == "__main__":
    unittest.main()
