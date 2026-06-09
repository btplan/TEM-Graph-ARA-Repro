import csv
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class Stage1FinalizeSelectionTests(unittest.TestCase):
    def test_finalize_accepts_all_v2_candidates_and_copies_selected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            for subdir in ("images", "position", "radius", "positionRadius"):
                (source / subdir).mkdir(parents=True)
            for image_id in ("00001", "00002"):
                (source / "images" / f"{image_id}.png").write_bytes(b"png")
                (source / "position" / f"{image_id}.txt").write_text("1 2\n", encoding="utf-8")
                (source / "radius" / f"{image_id}.txt").write_text("3\n", encoding="utf-8")
                (source / "positionRadius" / f"{image_id}.txt").write_text(
                    "1 2 3\n", encoding="utf-8"
                )

            stage1 = root / "outputs" / "stage1"
            stage1.mkdir(parents=True)
            candidates = stage1 / "selected_images_candidates_v2.csv"
            with candidates.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "candidate_rank",
                        "image_id",
                        "image_path",
                        "position_path",
                        "radius_path",
                        "positionRadius_path",
                        "width",
                        "height",
                    ],
                )
                writer.writeheader()
                for rank, image_id in enumerate(("00001", "00002"), start=1):
                    writer.writerow(
                        {
                            "candidate_rank": rank,
                            "image_id": image_id,
                            "image_path": source / "images" / f"{image_id}.png",
                            "position_path": source / "position" / f"{image_id}.txt",
                            "radius_path": source / "radius" / f"{image_id}.txt",
                            "positionRadius_path": source
                            / "positionRadius"
                            / f"{image_id}.txt",
                            "width": "256",
                            "height": "256",
                        }
                    )
            review = stage1 / "manual_review_template_v2.csv"
            review.write_text(
                "candidate_rank,image_id,reviewer_decision,include_in_stage2\n"
                "1,00001,pending,pending\n"
                "2,00002,pending,pending\n",
                encoding="utf-8",
            )

            config = root / "finalize.yaml"
            config.write_text(
                f"""
seed: 42
manual_acceptance:
  reviewer_decision: accept
  include_in_stage2: true
  use_for_localization: true
  use_for_graph: true
  split: stage2_all
  comment: accepted for test
inputs:
  selected_images_candidates_csv: {candidates.as_posix()}
  manual_review_template_csv: {review.as_posix()}
outputs:
  selected_images_csv: {(stage1 / "selected_images.csv").as_posix()}
  final_selected_contact_sheet_html: {(stage1 / "final_selected_contact_sheet.html").as_posix()}
  stage1_summary_md: {(stage1 / "stage1_summary.md").as_posix()}
selected_raw:
  images_dir: {(root / "data" / "selected_raw" / "images").as_posix()}
  position_dir: {(root / "data" / "selected_raw" / "position").as_posix()}
  radius_dir: {(root / "data" / "selected_raw" / "radius").as_posix()}
  positionRadius_dir: {(root / "data" / "selected_raw" / "positionRadius").as_posix()}
ara:
  exploration_log_path: {(root / "ara" / "EXPLORATION_LOG.md").as_posix()}
  evidence_path: {(root / "ara" / "EVIDENCE.md").as_posix()}
  skills:
    tem_image_selection: {(root / "ara" / "SKILLS" / "tem-image-selection" / "SKILL.md").as_posix()}
""",
                encoding="utf-8",
            )

            from tem_graph_ara.stage1_finalize_selection import finalize_selection

            summary = finalize_selection(config)

            self.assertEqual(summary["selected_count"], 2)
            selected_path = Path(summary["selected_images_csv"])
            self.assertTrue(selected_path.exists())
            with selected_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["image_id"] for row in rows], ["00001", "00002"])
            self.assertTrue(all(row["reviewer_decision"] == "accept" for row in rows))
            self.assertTrue(all(row["include_in_stage2"] == "true" for row in rows))
            self.assertTrue(all(row["use_for_localization"] == "true" for row in rows))
            self.assertTrue(all(row["use_for_graph"] == "true" for row in rows))
            self.assertTrue(all("data/selected_raw" in row["image_path"] for row in rows))
            self.assertTrue((root / "data" / "selected_raw" / "images" / "00001.png").exists())
            self.assertTrue((root / "data" / "selected_raw" / "position" / "00002.txt").exists())
            self.assertTrue(Path(summary["final_selected_contact_sheet_html"]).exists())
            self.assertTrue(Path(summary["stage1_summary_md"]).exists())
            self.assertTrue(Path(summary["evidence_path"]).exists())


if __name__ == "__main__":
    unittest.main()
