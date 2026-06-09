import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_sample(sample_id, label, split, image_id="img_test", feature_value=0.5):
    return {
        "synthetic_sample_id": sample_id,
        "synthetic_parent_sample_id": sample_id.rsplit("__", 1)[0],
        "image_id": image_id,
        "center_node_id": 1,
        "node_ids": [1, 2, 3],
        "features": [[feature_value for _ in range(9)] for _ in range(3)],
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


def write_point_predictor_checkpoint(path, use_coords):
    import torch

    from tem_graph_ara.stage6_egnn import EGNNClassifier

    model = EGNNClassifier(input_dim=9, hidden_dim=6, n_layers=2, num_classes=3, use_coords=use_coords)
    for parameter in model.parameters():
        parameter.data.zero_()
    model.classifier[2].bias.data[1] = 10.0
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "model": {"input_dim": 9, "hidden_dim": 6, "n_layers": 2, "num_classes": 3},
                "labels": {"class_names": ["normal", "point_defect_like", "line_defect_like"]},
            },
            "use_coords": use_coords,
        },
        path,
    )


class Stage6bEGNNDiagnosticsTests(unittest.TestCase):
    def test_diagnostics_infers_predictions_and_reports_test_normal_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = [
                make_sample("train_normal__normal", "normal", "train", "img_train", 0.8),
                make_sample("train_point__point", "point_defect_like", "train", "img_train", 0.2),
                make_sample("val_line__line", "line_defect_like", "val", "img_val", 0.3),
                make_sample("test_normal__normal", "normal", "test", "img_test", 0.9),
                make_sample("test_point__point", "point_defect_like", "test", "img_test", 0.2),
                make_sample("test_line__line", "line_defect_like", "test", "img_test", 0.3),
            ]
            pkl_path = root / "outputs" / "stage5" / "synthetic_graph_samples.pkl"
            pkl_path.parent.mkdir(parents=True)
            with pkl_path.open("wb") as handle:
                pickle.dump(samples, handle)
            labels_csv = root / "outputs" / "stage5" / "synthetic_labels.csv"
            labels_csv.write_text(
                "synthetic_sample_id,synthetic_parent_sample_id,image_id,split,label,label_source,"
                "synthetic_operation,n_nodes,n_edges,synthetic_nodes,main_train_candidate\n",
                encoding="utf-8",
            )
            dataset_summary = root / "outputs" / "stage5" / "synthetic_dataset_summary.csv"
            dataset_summary.write_text("label,n_samples,n_train,n_val,n_test,label_source\n", encoding="utf-8")

            with_ckpt = root / "outputs" / "stage6" / "egnn_with_coords" / "best_model.pt"
            without_ckpt = root / "outputs" / "stage6" / "egnn_without_coords" / "best_model.pt"
            write_point_predictor_checkpoint(with_ckpt, True)
            write_point_predictor_checkpoint(without_ckpt, False)
            for model_name in ("egnn_with_coords", "egnn_without_coords"):
                model_dir = root / "outputs" / "stage6" / model_name
                (model_dir / "metrics.json").write_text(
                    json.dumps({"test": {"per_class_f1": {"normal": 0.0}}}),
                    encoding="utf-8",
                )
                (model_dir / "train_log.csv").write_text(
                    "epoch,train_loss,val_macro_f1\n1,1.0,0.5\n",
                    encoding="utf-8",
                )
            ablation_csv = root / "outputs" / "stage6" / "egnn_ablation_summary.csv"
            ablation_csv.write_text(
                "model_name,use_coords,test_accuracy,test_macro_f1,normal_f1,"
                "point_defect_like_f1,line_defect_like_f1,n_train,n_val,n_test,notes\n",
                encoding="utf-8",
            )
            config = root / "stage6b.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  synthetic_graph_samples_pkl: {pkl_path.as_posix()}
  synthetic_labels_csv: {labels_csv.as_posix()}
  synthetic_dataset_summary_csv: {dataset_summary.as_posix()}
  with_coords_metrics_json: {(root / "outputs" / "stage6" / "egnn_with_coords" / "metrics.json").as_posix()}
  without_coords_metrics_json: {(root / "outputs" / "stage6" / "egnn_without_coords" / "metrics.json").as_posix()}
  with_coords_train_log_csv: {(root / "outputs" / "stage6" / "egnn_with_coords" / "train_log.csv").as_posix()}
  without_coords_train_log_csv: {(root / "outputs" / "stage6" / "egnn_without_coords" / "train_log.csv").as_posix()}
  ablation_summary_csv: {ablation_csv.as_posix()}
  with_coords_best_model_pt: {with_ckpt.as_posix()}
  without_coords_best_model_pt: {without_ckpt.as_posix()}
outputs:
  stage6b_dir: {(root / "outputs" / "stage6b").as_posix()}
  with_coords_predictions_csv: {(root / "outputs" / "stage6b" / "egnn_with_coords_predictions.csv").as_posix()}
  without_coords_predictions_csv: {(root / "outputs" / "stage6b" / "egnn_without_coords_predictions.csv").as_posix()}
  per_image_metrics_csv: {(root / "outputs" / "stage6b" / "per_image_metrics.csv").as_posix()}
  per_split_label_counts_csv: {(root / "outputs" / "stage6b" / "per_split_label_counts.csv").as_posix()}
  feature_distribution_by_label_csv: {(root / "outputs" / "stage6b" / "feature_distribution_by_label.csv").as_posix()}
  feature_distribution_by_image_csv: {(root / "outputs" / "stage6b" / "feature_distribution_by_image.csv").as_posix()}
  normal_failure_cases_html: {(root / "outputs" / "stage6b" / "normal_failure_cases.html").as_posix()}
  normal_failure_cases_png: {(root / "outputs" / "stage6b" / "normal_failure_cases.png").as_posix()}
  report_md: {(root / "outputs" / "stage6b" / "stage6b_diagnostic_report.md").as_posix()}
labels:
  class_names:
    - normal
    - point_defect_like
    - line_defect_like
diagnostics:
  max_failure_examples: 12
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

            from tem_graph_ara.stage6b_egnn_diagnostics import run_stage6b_diagnostics

            result = run_stage6b_diagnostics(config)

            self.assertEqual(result["with_coords_test_normal_error_majority"], "point_defect_like")
            self.assertTrue(Path(result["with_coords_predictions_csv"]).exists())
            self.assertTrue(Path(result["per_image_metrics_csv"]).exists())
            self.assertTrue(Path(result["normal_failure_cases_html"]).exists())
            self.assertIn("normal_f1=0", Path(result["report_md"]).read_text())
            predictions = Path(result["with_coords_predictions_csv"]).read_text(encoding="utf-8")
            self.assertIn("test_normal__normal", predictions)
            self.assertIn(",normal,point_defect_like,false,", predictions)


if __name__ == "__main__":
    unittest.main()
