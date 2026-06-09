import csv
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class Stage3CManualGraphQATests(unittest.TestCase):
    def test_manual_graph_qa_downgrades_sparse_pass_graphs_without_changing_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_stats = root / "outputs" / "stage3_corrected" / "graph_stats.csv"
            graph_stats.parent.mkdir(parents=True)
            fieldnames = [
                "image_id",
                "n_centers_raw",
                "n_nodes",
                "n_removed_out_of_bounds",
                "n_edges_raw",
                "n_edges",
                "median_nn_distance",
                "edge_threshold",
                "mean_degree",
                "status",
                "train_candidate",
                "notes",
            ]
            with graph_stats.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(
                    {
                        "image_id": "08092",
                        "n_centers_raw": "72",
                        "n_nodes": "72",
                        "n_removed_out_of_bounds": "0",
                        "n_edges_raw": "198",
                        "n_edges": "33",
                        "median_nn_distance": "16.000000",
                        "edge_threshold": "23.200000",
                        "mean_degree": "0.916667",
                        "status": "pass",
                        "train_candidate": "true",
                        "notes": "input_stage2c_corrected_centers",
                    }
                )
                writer.writerow(
                    {
                        "image_id": "13825",
                        "n_centers_raw": "61",
                        "n_nodes": "61",
                        "n_removed_out_of_bounds": "0",
                        "n_edges_raw": "167",
                        "n_edges": "54",
                        "median_nn_distance": "21.049179",
                        "edge_threshold": "30.521309",
                        "mean_degree": "1.770492",
                        "status": "pass",
                        "train_candidate": "true",
                        "notes": "input_stage2c_corrected_centers",
                    }
                )
                writer.writerow(
                    {
                        "image_id": "13231",
                        "n_centers_raw": "256",
                        "n_nodes": "256",
                        "n_removed_out_of_bounds": "0",
                        "n_edges_raw": "752",
                        "n_edges": "705",
                        "median_nn_distance": "16.000000",
                        "edge_threshold": "23.200000",
                        "mean_degree": "5.507812",
                        "status": "pass",
                        "train_candidate": "true",
                        "notes": "input_stage2c_corrected_centers",
                    }
                )

            config = root / "stage3c_manual_graph_qa.yaml"
            config.write_text(
                f"""
seed: 42
inputs:
  graph_stats_csv: {graph_stats.as_posix()}
outputs:
  manual_graph_qa_csv: {(root / "outputs" / "stage3_corrected" / "manual_graph_qa.csv").as_posix()}
  summary_md: {(root / "outputs" / "stage3_corrected" / "stage3_corrected_summary.md").as_posix()}
decisions:
  "08092":
    position_alignment_ok: true
    graph_topology_ok: false
    train_candidate_after: false
    manual_decision: keep_for_QA_not_main_training
    notes: "position_alignment_ok_but_graph_is_pairwise_or_sparse; no_clear_2d_neighbor_graph; keep_for_QA_or_failure_case; not_for_main_training"
  "13825":
    position_alignment_ok: true
    graph_topology_ok: false
    train_candidate_after: false
    manual_decision: keep_for_QA_not_main_training
    notes: "position_alignment_ok_but_graph_is_chain_like; row_only_edges; keep_for_QA_or_failure_case; not_for_main_training"
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_path: {(root / "ara" / "EVIDENCE.md").as_posix()}
  task_graph_path: {(root / "ara" / "TASK_GRAPH.yaml").as_posix()}
  skills:
    delaunay_graph_construction: {(root / "ara" / "SKILLS" / "delaunay-graph-construction" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage3c_manual_graph_qa import apply_manual_graph_qa

            result = apply_manual_graph_qa(config)

            self.assertEqual(result["updated_images"], ["08092", "13825"])
            with graph_stats.open(newline="", encoding="utf-8") as handle:
                rows = {row["image_id"]: row for row in csv.DictReader(handle)}
            self.assertEqual(rows["08092"]["status"], "pass")
            self.assertEqual(rows["08092"]["train_candidate"], "false")
            self.assertIn("no_clear_2d_neighbor_graph", rows["08092"]["notes"])
            self.assertEqual(rows["13825"]["status"], "pass")
            self.assertEqual(rows["13825"]["train_candidate"], "false")
            self.assertIn("row_only_edges", rows["13825"]["notes"])
            self.assertEqual(rows["13231"]["train_candidate"], "true")

            manual_qa = Path(result["manual_graph_qa_csv"])
            with manual_qa.open(newline="", encoding="utf-8") as handle:
                qa_rows = {row["image_id"]: row for row in csv.DictReader(handle)}
            self.assertEqual(qa_rows["08092"]["position_alignment_ok"], "true")
            self.assertEqual(qa_rows["08092"]["graph_topology_ok"], "false")
            self.assertEqual(
                qa_rows["08092"]["manual_decision"],
                "keep_for_QA_not_main_training",
            )
            self.assertEqual(qa_rows["08092"]["train_candidate_before"], "true")
            self.assertEqual(qa_rows["08092"]["train_candidate_after"], "false")
            self.assertIn("Manual Graph QA", Path(result["summary_md"]).read_text())


if __name__ == "__main__":
    unittest.main()
