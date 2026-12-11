"""CODA annotated novel-class recall and incremental detections over YOLO.

No score-based AP: see README regarding CODA annotation coverage and Florence scores.
"""
import argparse
import json
from pathlib import Path
from rare_hazards.data import load_coda
from rare_hazards.metrics import matched_gt_indices


def evaluate(coda_samples, result_by_model, threshold):
    by_id = {s["id"]: s for s in coda_samples}
    models = sorted(result_by_model)
    if not models:
        raise ValueError("No prediction files to evaluate")
    pred_rows = {n: {r["image_id"]: r for r in data["images"]}
                 for n, data in result_by_model.items()}
    ids = set(pred_rows[models[0]])
    if not ids:
        raise ValueError(f"No predictions for {models[0]}")
    for name, rows in pred_rows.items():
        if len(rows) != len(result_by_model[name]["images"]):
            raise ValueError(f"Duplicate image IDs in predictions for {name}")
        if set(rows) != ids:
            raise ValueError("Prediction files have different sets of image IDs; use the same split and seed")
        for image_id, row in rows.items():
            if image_id not in by_id:
                raise ValueError(f"Unknown CODA image ID {image_id} in predictions for {name}")
            if "file_name" in row and Path(row["file_name"]).name != Path(by_id[image_id]["file_name"]).name:
                raise ValueError(f"Filename mismatch for CODA image ID {image_id} in predictions for {name}")
    count = {n: 0 for n in models}
    recovered = {n: 0 for n in models if n != "yolo26n"}
    denom = 0
    yolo_missed = 0
    illustrations = []
    for im_id in sorted(ids):
        sample = by_id[im_id]
        targets = [g for g in sample["gt"] if g["novel"]]
        gt_boxes = [g["box"] for g in targets]
        denom += len(targets)
        hit = {}
        for n in models:
            pred = pred_rows[n][im_id]["predictions"]
            hit[n] = matched_gt_indices(gt_boxes, pred["boxes"], threshold)
            count[n] += len(hit[n])
        if "yolo26n" in models:
            missed = set(range(len(targets))) - hit["yolo26n"]
            yolo_missed += len(missed)
            for n in recovered:
                new = hit[n] & missed
                recovered[n] += len(new)
                if new:
                    illustrations.append({"image_id": im_id, "file_name": sample["file_name"],
                                          "model": n, "recovered_gt_ids": [targets[k]["id"] for k in sorted(new)]})
    summary = {
        "evaluated_images": len(ids), "annotated_novel_objects": denom,
        "iou_threshold": threshold,
        "models": {n: {"detected_annotated_novel_objects": count[n],
                       "novel_recall": count[n] / denom if denom else None,
                       "timing": result_by_model[n].get("timing"),
                       "peak_pytorch_allocated_gb": result_by_model[n].get("peak_pytorch_allocated_gb")}
                   for n in models},
        "yolo_missed_annotated_novel_objects": yolo_missed if "yolo26n" in models else None,
        "recovered_by_model": {
            n: {"recovered_count": c, "recovery_rate": c / yolo_missed if yolo_missed else None}
            for n, c in recovered.items()},
        "example_recoveries": illustrations[:50],
        "caveat": "Novel annotations are non-exhaustive. Recall is on annotated novel-class instances only;"
                  " this is not a false-positive or AP evaluation.",
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coda-root", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--prediction", action="append", required=True,
                    help="MODEL=PATH, e.g. yolo26n=results/val_yolo26n.json")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--output", default="results/summary_coda.json")
    args = ap.parse_args()
    if not 0 < args.iou <= 1:
        ap.error("--iou must be in (0, 1]")
    results = {}
    for entry in args.prediction:
        name, separator, filename = entry.partition("=")
        if not separator or not name or not filename:
            ap.error(f"Expected MODEL=PATH, got {entry!r}")
        if name in results:
            ap.error(f"Duplicate prediction label {name!r}")
        results[name] = json.loads(Path(filename).read_text(encoding="utf-8"))
        if results[name]["config"]["split"] != args.split:
            raise ValueError(f"Split mismatch in {filename}")
    summary = evaluate(load_coda(args.coda_root, args.split), results, args.iou)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
