"""Exercise saved-result comparisons without downloading models or datasets."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from rare_hazards.models import FLORENCE_FT_MODEL, FLORENCE_OPEN_VOCAB_MODEL
from visualize_coda import MODELS, load_predictions, main


class TestCODAVisualization(unittest.TestCase):
    def test_skips_inverted_box_and_keeps_prediction_arrays_aligned(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.json"
            model = FLORENCE_OPEN_VOCAB_MODEL
            path.write_text(json.dumps({
                "config": {"model": model, "split": "test"},
                "images": [{"image_id": 976, "predictions": {
                    "boxes": [[642, 629, 602, 629], [10, 20, 30, 40]],
                    "labels": ["fallen object", "traffic cone"],
                    "scores": [None, None],
                }}],
            }))
            with self.assertWarnsRegex(UserWarning, "Skipped 1 prediction boxes"):
                rows = load_predictions({model: path}, "test")
            self.assertEqual(rows[model][976]["predictions"], {
                "boxes": [[10, 20, 30, 40]], "labels": ["traffic cone"], "scores": [None],
            })

    def render_fixture(self, scope, focus):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split_dir = root / "CODA" / "val"
            (split_dir / "images").mkdir(parents=True)
            Image.new("RGB", (640, 320), "white").save(split_dir / "images" / "scene.jpg")
            annotations = {
                "images": [{"id": 3, "file_name": "scene.jpg"}],
                "categories": [{"id": 1, "name": "cone"}, {"id": 2, "name": "car"}],
                "annotations": [
                    {"id": 11, "image_id": 3, "category_id": 1, "bbox": [50, 50, 50, 50]},
                    {"id": 12, "image_id": 3, "category_id": 2, "bbox": [200, 50, 50, 50]},
                ],
            }
            (split_dir / "annotations.json").write_text(json.dumps(annotations))
            output = root / "comparisons"
            argv = ["visualize_coda.py", "--coda-root", str(root / "CODA"),
                    "--output", str(output), "--score-threshold", "0.25",
                    "--gt-scope", scope, "--focus", focus, "--image-id", "3"]
            for model in MODELS:
                # YOLO's box is filtered out. Florence must retain its unscored box.
                # DINO localizes both targets with deliberately wrong class labels:
                # localization matching must remain class-agnostic.
                predictions = {"boxes": [[50, 50, 100, 100]], "labels": ["wrong class"],
                               "scores": [None if model in (FLORENCE_FT_MODEL, FLORENCE_OPEN_VOCAB_MODEL) else
                                          0.1 if model == "yolo26n" else 0.9]}
                if model == "grounding_dino_tiny":
                    predictions["boxes"].append([200, 50, 250, 100])
                    predictions["labels"].append("another wrong class")
                    predictions["scores"].append(0.8)
                path = root / f"{model}.json"
                path.write_text(json.dumps({"config": {"model": model, "split": "val"},
                                            "images": [{"image_id": 3, "file_name": "scene.jpg",
                                                        "predictions": predictions}]}))
                argv.extend(["--prediction", f"{model}={path}"])
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(len(manifest["images"]), 1)
            row = manifest["images"][0]
            with Image.open(output / row["visualization"]) as comparison:
                comparison.verify()
            self.assertIn(row["visualization"], (output / "index.html").read_text())
            return row

    def test_novel_recovery_with_score_filter_and_unscored_florence(self):
        row = self.render_fixture("novel", "recoveries")
        self.assertEqual(row["target_gt_ids"], [11])
        self.assertEqual(row["models"]["yolo26n"]["prediction_count"], 0)
        self.assertEqual(row["models"]["yolo26n"]["missed_gt_ids"], [11])
        for model in MODELS[1:]:
            self.assertEqual(row["models"][model]["recovered_from_yolo_gt_ids"], [11])

    def test_all_scope_includes_missed_common_objects(self):
        row = self.render_fixture("all", "yolo-misses")
        self.assertEqual(row["target_gt_ids"], [11, 12])
        self.assertEqual(row["models"]["yolo26n"]["missed_gt_ids"], [11, 12])
        self.assertEqual(row["models"]["grounding_dino_tiny"]["matched_gt_ids"], [11, 12])
        for model in (FLORENCE_FT_MODEL, FLORENCE_OPEN_VOCAB_MODEL):
            self.assertEqual(row["models"][model]["missed_gt_ids"], [12])


if __name__ == "__main__":
    unittest.main()
