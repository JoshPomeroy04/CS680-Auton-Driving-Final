"""BDD100K 2D detection loader and shared-category mappings.

Supports a detection labels list or a directory of per-image annotations.
"""
import json
from pathlib import Path

# Only categories that can be meaningfully matched to native COCO-trained YOLO.
# BDD 'rider' and 'traffic sign' are omitted due to incompatible COCO label taxonomies.
CATEGORIES = ["person", "car", "truck", "bus", "train", "bike", "motor", "traffic light"]
ALIASES = {
    "person": "person", "pedestrian": "person", "people": "person",
    "car": "car", "automobile": "car",
    "truck": "truck", "lorry": "truck",
    "bus": "bus", "train": "train",
    "bike": "bike", "bicycle": "bike", "cycle": "bike",
    "motor": "motor", "motorcycle": "motor", "motorbike": "motor",
    "traffic light": "traffic light", "traffic signal": "traffic light",
}


def canonical_label(s):
    s = str(s).strip().lower().replace("_", " ")
    for prefix in ("a ", "an ", "the "):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return ALIASES.get(s)


def _read_frames(labels_path):
    if labels_path.is_dir():
        files = sorted(labels_path.glob("*.json"))
        if not files:
            raise ValueError(f"No BDD annotation JSON files in {labels_path}")
        for path in files:
            annotation = json.loads(path.read_text(encoding="utf-8"))
            frames = annotation["frames"]
            if len(frames) != 1:
                raise ValueError(f"Expected one frame in BDD image annotation {path}")
            name = annotation["name"]
            yield {
                "name": name if Path(name).suffix else f"{name}.jpg",
                "attributes": annotation.get("attributes", {}),
                "labels": frames[0].get("objects", []),
            }
    else:
        frames = json.loads(labels_path.read_text(encoding="utf-8"))
        if not isinstance(frames, list):
            raise ValueError(f"Expected a BDD detection labels list in {labels_path}; "
                             "pass the containing directory for per-image annotations")
        yield from frames


def load_bdd(images_dir, labels_file):
    root = Path(images_dir)
    samples = []
    for idx, frame in enumerate(_read_frames(Path(labels_file))):
        boxes = []
        for lab in frame.get("labels", []):
            name = canonical_label(lab.get("category", ""))
            b = lab.get("box2d")
            if name in CATEGORIES and b:
                xyxy = [float(b[k]) for k in ("x1", "y1", "x2", "y2")]
                if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
                    boxes.append({"category": name, "box": xyxy})
        img_path = root / frame["name"]
        samples.append({"id": idx + 1, "name": frame["name"],
                        "path": str(img_path), "gt": boxes,
                        "attributes": frame.get("attributes", {})})
    return samples
