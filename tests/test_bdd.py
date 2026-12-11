import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from rare_hazards.bdd import canonical_label, load_bdd

class TestBDDMapping(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(canonical_label("bicycle"), "bike")
        self.assertEqual(canonical_label("a motorcycle"), "motor")
        self.assertEqual(canonical_label("pedestrian"), "person")
        self.assertIsNone(canonical_label("stop sign"))

    def test_per_image_annotations_match_detection_list(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            annotations = root / "annotations"
            annotations.mkdir()
            objects = [{"category": "bicycle",
                        "box2d": {"x1": 1, "y1": 2, "x2": 10, "y2": 20}}]
            attributes = {"weather": "rainy", "timeofday": "night"}
            (annotations / "b.json").write_text(json.dumps(
                {"name": "b.jpg", "frames": [{"objects": []}]}))
            (annotations / "a.json").write_text(json.dumps(
                {"name": "a", "attributes": attributes, "frames": [{"objects": objects}]}))
            labels = root / "labels.json"
            labels.write_text(json.dumps([
                {"name": "a.jpg", "labels": objects, "attributes": attributes},
                {"name": "b.jpg", "labels": []},
            ]))
            samples = load_bdd(root / "images", annotations)
            self.assertEqual(samples, load_bdd(root / "images", labels))
            self.assertEqual([sample["id"] for sample in samples], [1, 2])
            self.assertEqual(samples[0]["gt"], [{"category": "bike", "box": [1, 2, 10, 20]}])

if __name__ == "__main__":
    unittest.main()
