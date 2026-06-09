import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_sample(parent_id, label, split, coords):
    return {
        "geometry_sample_id": f"{parent_id}__{label}",
        "geometry_parent_sample_id": parent_id,
        "image_id": "test_image",
        "center_node_id": 0,
        "node_ids": [0, 1, 2, 3],
        "features": [[0.5 for _ in range(9)] for _ in range(4)],
        "coords": coords,
        "rel_coords": coords,
        "edge_index": [[0, 0, 0, 1, 2], [1, 2, 3, 2, 3]],
        "center_node_local_index": 0,
        "label": label,
        "label_source": f"synthetic_geometry_{label}",
        "split": split,
        "main_train_candidate": True,
        "synthetic_operation": label,
        "synthetic_nodes": [1] if label != "geometry_normal" else [],
    }


class Stage8bGeometryDiagnosticsTests(unittest.TestCase):
    def test_diagnostics_baseline_and_enhanced_training_write_expected_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = []
            templates = {
                "geometry_normal": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                "point_distortion_like": [[0.0, 0.0], [2.2, 0.0], [0.0, 1.0], [1.0, 1.0]],
                "line_distortion_like": [[0.0, 0.0], [1.8, 0.0], [3.6, 0.0], [5.4, 0.0]],
            }
            for split in ("train", "val", "test"):
                for index in range(3):
                    for label, coords in templates.items():
                        samples.append(make_sample(f"{split}_{index}", label, split, coords))
            pkl_path = root / "geometry_graph_samples.pkl"
            with pkl_path.open("wb") as handle:
                pickle.dump(samples, handle)

            stage8_dir = root / "outputs" / "stage8_geometry_egnn"
            stage8_dir.mkdir(parents=True)
            (stage8_dir / "geometry_egnn_ablation_summary.csv").write_text(
                "model_name,use_coords,test_accuracy,test_macro_f1,geometry_normal_f1,point_distortion_like_f1,line_distortion_like_f1,n_train,n_val,n_test,notes\n"
                "egnn_with_coords,true,0.33333333,0.16922548,0.0,0.5,0.0,9,9,9,stage8_failed\n"
                "egnn_without_coords,false,0.33333333,0.16666667,0.0,0.0,0.5,9,9,9,stage8_failed\n",
                encoding="utf-8",
            )
            config = root / "stage8b_geometry_diagnostics.yaml"
            out = root / "outputs" / "stage8b"
            config.write_text(
                f"""
seed: 42
inputs:
  geometry_graph_samples_pkl: {pkl_path.as_posix()}
  geometry_labels_csv: {(root / "geometry_labels.csv").as_posix()}
  stage8_dir: {stage8_dir.as_posix()}
outputs:
  stage8b_dir: {out.as_posix()}
  geometry_stat_features_csv: {(out / "geometry_stat_features.csv").as_posix()}
  geometry_stat_by_label_csv: {(out / "geometry_stat_by_label.csv").as_posix()}
  geometry_stat_distribution_png: {(out / "geometry_stat_distribution.png").as_posix()}
  geometry_diagnostic_report_md: {(out / "stage8b_geometry_diagnostic_report.md").as_posix()}
  geometry_stats_baseline_metrics_csv: {(out / "geometry_stats_baseline_metrics.csv").as_posix()}
  geometry_stats_baseline_confusion_matrix_png: {(out / "geometry_stats_baseline_confusion_matrix.png").as_posix()}
  final_diagnostic_report_md: {(out / "stage8b_final_diagnostic_report.md").as_posix()}
  enhanced_ablation_summary_csv: {(out / "enhanced_geometry_egnn_ablation_summary.csv").as_posix()}
  enhanced_training_curves_png: {(out / "enhanced_geometry_egnn_training_curves.png").as_posix()}
  enhanced_ablation_barplot_png: {(out / "enhanced_geometry_egnn_ablation_barplot.png").as_posix()}
model:
  input_dim: 9
  hidden_dim: 8
  n_layers: 1
  num_classes: 3
training:
  batch_size: 6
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

            from tem_graph_ara.stage8b_enhanced_geometry_egnn import train_enhanced_from_config
            from tem_graph_ara.stage8b_geometry_diagnostics import run_stage8b_diagnostics

            diagnostics = run_stage8b_diagnostics(config)
            self.assertTrue(Path(diagnostics["geometry_stat_features_csv"]).exists())
            self.assertTrue(Path(diagnostics["geometry_stats_baseline_metrics_csv"]).exists())
            stats_text = Path(diagnostics["geometry_stat_features_csv"]).read_text(encoding="utf-8")
            self.assertIn("mean_pairwise_distance", stats_text)
            metrics_text = Path(diagnostics["geometry_stats_baseline_metrics_csv"]).read_text(encoding="utf-8")
            self.assertIn("LogisticRegression", metrics_text)
            self.assertIn("RandomForest", metrics_text)

            with_result = train_enhanced_from_config(config, use_coords=True)
            without_result = train_enhanced_from_config(config, use_coords=False)
            self.assertTrue(Path(with_result["metrics_json"]).exists())
            self.assertTrue(Path(without_result["metrics_json"]).exists())
            self.assertTrue((out / "enhanced_geometry_egnn_ablation_summary.csv").exists())
            self.assertTrue((out / "stage8b_final_diagnostic_report.md").exists())
            with_metrics = json.loads(Path(with_result["metrics_json"]).read_text(encoding="utf-8"))
            self.assertEqual(with_metrics["label_policy"]["dataset"], "geometry_sensitive_synthetic_stage8b")
            report = (out / "stage8b_final_diagnostic_report.md").read_text(encoding="utf-8")
            self.assertIn("Stage 8 failure", report)
            claims = (root / "ara" / "CLAIMS.md").read_text(encoding="utf-8")
            self.assertIn("Stage 8 original geometry EGNN did not learn", claims)


if __name__ == "__main__":
    unittest.main()
