"""BDD100K common-class recall by condition, with optional COCO-style AP.

Evaluates eight shared categories. Both Florence modes return unscored boxes
and support recall evaluation.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from rare_hazards.bdd import load_bdd, CATEGORIES, canonical_label
from rare_hazards.metrics import matched_gt_indices


def matching_stats(samples, rows, threshold):
    by_pred = {r["image_id"]: r for r in rows}
    groups = defaultdict(lambda: [0, 0])  # detected, annotated
    for s in samples:
        if s["id"] not in by_pred:
            continue
        pred = by_pred[s["id"]]["predictions"]
        pcl = [canonical_label(lab) for lab in pred["labels"]]
        for category in CATEGORIES:
            gt = [g["box"] for g in s["gt"] if g["category"] == category]
            boxes = [b for b, c in zip(pred["boxes"], pcl) if c == category]
            hits = len(matched_gt_indices(gt, boxes, threshold))
            attrs = s["attributes"]
            for group in ("overall", "timeofday:" + str(attrs.get("timeofday", "unknown")),
                          "weather:" + str(attrs.get("weather", "unknown"))):
                groups[group][0] += hits
                groups[group][1] += len(gt)
    return {k: {"detected": v[0], "annotated": v[1],
                "recall": v[0]/v[1] if v[1] else None}
            for k,v in groups.items()}


def standard_ap(samples, rows):
    """Return COCO AP[.50:.95] and AP50 or an explanatory status."""
    row_by_id = {r["image_id"]: r for r in rows}
    if any(s is None for row in rows for s in row["predictions"]["scores"]):
        return {"status": "not_available: model output has no calibrated detection scores"}
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return {"status": "not_available: pip install pycocotools"}
    category_ids = {n: i+1 for i,n in enumerate(CATEGORIES)}
    ann = []
    detections = []
    used = [s for s in samples if s["id"] in row_by_id]
    for s in used:
        for g in s["gt"]:
            x1,y1,x2,y2 = g["box"]
            ann.append({"id":len(ann)+1, "image_id":s["id"],
                        "category_id":category_ids[g["category"]],
                        "bbox":[x1,y1,x2-x1,y2-y1], "area":(x2-x1)*(y2-y1), "iscrowd":0})
        r = row_by_id[s["id"]]["predictions"]
        for b, score, label in zip(r["boxes"], r["scores"], r["labels"]):
            name = canonical_label(label)
            if name not in category_ids:
                continue
            x1,y1,x2,y2 = b
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append({"image_id":s["id"], "category_id":category_ids[name],
                               "bbox":[x1,y1,x2-x1,y2-y1], "score":float(score)})
    if not detections:
        return {"status": "no_mapped_predictions"}
    gt_api = COCO()
    gt_api.dataset = {"info": {"description": "BDD100K shared classes"},
                      "licenses": [],
                      "images": [{"id":s["id"], "file_name":s["name"]} for s in used],
                      "categories": [{"id":k, "name":n} for n,k in category_ids.items()],
                      "annotations": ann}
    gt_api.createIndex()
    dt_api = gt_api.loadRes(detections)
    evaluator = COCOeval(gt_api, dt_api, "bbox")
    evaluator.params.imgIds = [s["id"] for s in used]
    evaluator.params.catIds = list(category_ids.values())
    evaluator.params.maxDets = [1,10,100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {"mAP50_95":float(evaluator.stats[0]), "mAP50":float(evaluator.stats[1]),
            "note":"Calculated on 8 explicitly mapped shared classes, not all 10 BDD classes"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--labels", required=True, help="Per-image annotation directory or detection labels JSON")
    ap.add_argument("--prediction", required=True, help="results/bdd_yolo26n.json")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--output", default="results/summary_bdd.json")
    args = ap.parse_args()
    if not 0 < args.iou <= 1:
        ap.error("--iou must be in (0, 1]")
    samples = load_bdd(args.images_dir, args.labels)
    r = json.loads(Path(args.prediction).read_text(encoding="utf-8"))
    names_by_id = {sample["id"]: sample["name"] for sample in samples}
    seen = set()
    if not r["images"]:
        ap.error("The prediction file contains no image records")
    for row in r["images"]:
        image_id = row["image_id"]
        if image_id in seen:
            ap.error(f"Duplicate BDD image ID {image_id} in {args.prediction}")
        seen.add(image_id)
        if names_by_id.get(image_id) != row["file_name"]:
            ap.error(f"BDD image ID {image_id} does not match {row['file_name']!r} in the labels. "
                     "Use the same label source as the inference run.")
    groups = matching_stats(samples, r["images"], args.iou)
    ap_out = standard_ap(samples, r["images"])
    output = {"classes": CATEGORIES, "class_aware_recall": groups,
              "average_precision": ap_out,
              "timing":r.get("timing"), "peak_pytorch_allocated_gb":r.get("peak_pytorch_allocated_gb")}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    main()
