"""CODA2022 data loading; source format described at coda-dataset.github.io/documentation.html."""
from collections import defaultdict
import json
from pathlib import Path

# CODA's seven *common* categories; all other categories are the novel-class set.
COMMON = {"pedestrian", "cyclist", "car", "truck", "tram", "tricycle", "bus"}


def load_coda(dataset_root: str, split: str = "val"):
    split_dir = Path(dataset_root) / split
    ann_file = split_dir / "annotations.json"
    with open(ann_file, encoding="utf-8") as f:
        coco = json.load(f)
    cats = {int(c["id"]): c["name"] for c in coco["categories"]}
    by_image = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd", 0):
            continue
        x, y, w, h = (float(v) for v in a["bbox"])
        if w <= 0 or h <= 0:
            continue
        name = cats[int(a["category_id"])]
        by_image[int(a["image_id"])].append({
            "id": int(a["id"]),
            "category": name,
            "novel": name.strip().lower() not in COMMON,
            "corner_case": bool(a.get("corner_case", False)),
            "box": [x, y, x + w, y + h],
        })
    items = []
    for im in coco["images"]:
        filename = im["file_name"]
        path = split_dir / "images" / filename
        if not path.exists():
            path = split_dir / "images" / Path(filename).name
        items.append({
            "id": int(im["id"]),
            "file_name": filename,
            "path": str(path),
            "weather": im.get("weather"),
            "period": im.get("period"),
            "gt": by_image[int(im["id"])],
        })
    return sorted(items, key=lambda x: x["id"])
