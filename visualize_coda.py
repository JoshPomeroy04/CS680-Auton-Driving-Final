"""Render saved CODA predictions as GT / YOLO / DINO / Florence comparisons.

Uses Pillow and NumPy already required by this project; no inference or GPU.
Run `python visualize_coda.py --help` for selection and display options.
"""
import argparse
import html
import json
import math
from pathlib import Path
import warnings

from PIL import Image, ImageDraw, ImageFont

from rare_hazards.data import load_coda
from rare_hazards.metrics import matched_gt_indices
from rare_hazards.models import FLORENCE_FT_MODEL, FLORENCE_OPEN_VOCAB_MODEL


TITLES = {
    "yolo26n": "YOLO26n",
    "grounding_dino_tiny": "Grounding DINO Tiny",
    FLORENCE_FT_MODEL: "Florence-2 Base FT (Object Detection)",
    FLORENCE_OPEN_VOCAB_MODEL: "Florence-2 Base FT (Open Vocabulary Detection)",
}
MODELS = tuple(TITLES)
BLUE = "#38bdf8"
GREEN = "#4ade80"
RED = "#fb7185"
GOLD = "#facc15"
GRAY = "#cbd5e1"
BACKGROUND = "#111827"


def load_predictions(paths, split):
    """Validate result identity and index rows without silently dropping duplicates."""
    indexed = {}
    for model, filename in paths.items():
        path = Path(filename)
        data = json.loads(path.read_text(encoding="utf-8"))
        config = data["config"]
        if config["split"] != split or config["model"] != model:
            raise ValueError(f"Wrong model or split in {path}; expected {model}, {split}")
        rows = {}
        skipped_boxes = 0
        for row in data["images"]:
            image_id = int(row["image_id"])
            if image_id in rows:
                raise ValueError(f"Duplicate image ID {image_id} in {path}")
            pred = row["predictions"]
            if len({len(pred[k]) for k in ("boxes", "labels", "scores")}) != 1:
                raise ValueError(f"Unaligned prediction arrays for image {image_id} in {path}")
            valid_indices = []
            for index, (box, score) in enumerate(zip(pred["boxes"], pred["scores"])):
                if (len(box) != 4 or not all(math.isfinite(v) for v in box)
                        or (score is not None and not math.isfinite(score))):
                    raise ValueError(f"Invalid box or score for image {image_id} in {path}")
                # Inverted boxes already have zero IoU in the CODA evaluator.
                if box[2] < box[0] or box[3] < box[1]:
                    skipped_boxes += 1
                    continue
                valid_indices.append(index)
            if len(valid_indices) != len(pred["boxes"]):
                for key in ("boxes", "labels", "scores"):
                    pred[key] = [pred[key][index] for index in valid_indices]
            rows[image_id] = row
        if skipped_boxes:
            warnings.warn(f"Skipped {skipped_boxes} prediction boxes with inverted coordinates in {path}",
                          stacklevel=2)
        indexed[model] = rows
    return indexed


def compare_sample(sample, rows, score_threshold, scope, iou):
    """Use the same one-to-one localization matching as analyze_coda.py."""
    targets = [g for g in sample["gt"] if scope == "all" or g["novel"]]
    boxes = [g["box"] for g in targets]
    views = {}
    for model, model_rows in rows.items():
        pred = model_rows[sample["id"]]["predictions"]
        # Unscored Florence boxes are retained; never invent confidence scores.
        detections = [(box, label, score)
                      for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"])
                      if score is None or score >= score_threshold]
        hits = matched_gt_indices(boxes, [d[0] for d in detections], iou)
        views[model] = {"detections": detections, "hits": hits,
                        "misses": set(range(len(targets))) - hits}
    if "yolo26n" in views:
        yolo_misses = views["yolo26n"]["misses"]
        for view in views.values():
            view["recoveries"] = view["hits"] & yolo_misses
    return targets, views


def get_font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow 10.0 does not accept a size here.
            return ImageFont.load_default()


def caption(draw, xy, text, color, font, width, height):
    """Keep labels inside the image, including annotations near its edges."""
    text = str(text).replace("\n", " ")
    while len(text) > 1 and draw.textlength(text, font=font) > width - 8:
        text = text[:-2] + "…"
    bounds = draw.textbbox((0, 0), text, font=font)
    tw, th = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
    x = max(0, min(xy[0], width - tw))
    y = max(0, min(xy[1] - th, height - th))
    draw.rectangle((x, y, x + tw, y + th), fill=BACKGROUND)
    draw.text((x + 4, y + 3 - bounds[1]), text, fill=color, font=font)


def draw_box(draw, box, scale, size, color, text, font, dashed=False):
    w, h = size
    x1, y1, x2, y2 = [v * scale for v in box]
    x1, x2 = sorted((max(0, min(w - 1, x1)), max(0, min(w - 1, x2))))
    y1, y2 = sorted((max(0, min(h - 1, y1)), max(0, min(h - 1, y2))))
    if dashed:
        for start in range(int(x1), int(x2) + 1, 12):
            end = min(start + 6, x2)
            draw.line((start, y1, end, y1), fill=color, width=3)
            draw.line((start, y2, end, y2), fill=color, width=3)
        for start in range(int(y1), int(y2) + 1, 12):
            end = min(start + 6, y2)
            draw.line((x1, start, x1, end), fill=color, width=3)
            draw.line((x2, start, x2, end), fill=color, width=3)
    else:
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
    if text:
        caption(draw, (x1, y1), text, color, font, w, h)


def render_comparison(sample, targets, views, args, titles=TITLES):
    with Image.open(sample["path"]) as raw:
        image = raw.convert("RGB")
    scale = min(1.0, args.panel_width / image.width)
    size = (round(image.width * scale), max(1, round(image.height * scale)))
    image = image.resize(size, Image.Resampling.LANCZOS)
    w, h = size
    header = 84
    gap = 12
    footer_lines = [
        f"Image {sample['id']} | {sample['file_name']}",
        "GT: yellow = evaluated targets; gray = other annotations. Blue = model predictions.",
        "Model overlays: green dashed = localized GT; red dashed + MISS = missed GT.",
        f"Class-agnostic one-to-one IoU >= {args.iou:g}; target scope: {args.gt_scope}; score >= {args.score_threshold:g}.",
        "Florence is unscored (all boxes retained). Localization does not imply a correct class label.",
        "CODA annotations are incomplete: unmatched predictions are not necessarily false positives.",
    ]
    panels = [("Ground truth", None)] + [(title, model) for model, title in titles.items()]
    row_count = (len(panels) + 1) // 2
    panels_bottom = row_count * (h + header + gap) + gap
    canvas = Image.new("RGB", (2 * w + 3 * gap, panels_bottom + 148), BACKGROUND)
    title_font, font = get_font(22), get_font(15)
    text_draw = ImageDraw.Draw(canvas)
    for index, (title, model) in enumerate(panels):
        x = gap + (index % 2) * (w + gap)
        y = gap + (index // 2) * (h + header + gap)
        text_draw.text((x, y), title, fill="white", font=title_font)
        panel = image.copy()
        draw = ImageDraw.Draw(panel)
        if model is None:
            target_ids = {g["id"] for g in targets}
            # Draw evaluated targets last so small hazards remain visible.
            for gt in sorted(sample["gt"], key=lambda g: g["id"] in target_ids):
                color = GOLD if gt["id"] in target_ids else GRAY
                draw_box(draw, gt["box"], scale, size, color,
                         f"GT {gt['id']}: {gt['category']}" if args.labels else "", font)
            subtitle = f"{len(sample['gt'])} annotations | {len(targets)} evaluated targets"
            detail = "Target IDs correspond across panels."
        else:
            view = views[model]
            # Low confidence first, so high confidence detections appear on top.
            for box, label, score in sorted(view["detections"], key=lambda d: -1 if d[2] is None else d[2]):
                label = f"{label} {score:.3g}" if score is not None else f"{label} (unscored)"
                draw_box(draw, box, scale, size, BLUE, label if args.labels else "", font)
            for k, gt in enumerate(targets):
                missed = k in view["misses"]
                label = f"{'MISS' if missed else 'HIT'} GT {gt['id']}: {gt['category']}"
                draw_box(draw, gt["box"], scale, size, RED if missed else GREEN,
                         label if args.labels else "", font, dashed=True)
            subtitle = f"{len(view['detections'])} predictions | {len(view['hits'])}/{len(targets)} targets localized"
            detail = f"Missed: {len(view['misses'])}"
            if model != "yolo26n" and "recoveries" in view:
                detail += f" | Recovered from YOLO misses: {len(view['recoveries'])}"
        text_draw.text((x, y + 30), subtitle, fill=GRAY, font=font)
        text_draw.text((x, y + 53), detail, fill=GRAY, font=font)
        canvas.paste(panel, (x, y + header))
    footer_y = panels_bottom + 4
    for i, line in enumerate(footer_lines):
        text_draw.text((gap, footer_y + i * 23), line, fill=GRAY, font=font)
    return canvas


def write_gallery(output, records, settings, titles=TITLES):
    cards = []
    for row in records:
        filename = html.escape(row["visualization"], quote=True)
        caption_text = f"Image {row['image_id']}: {row['file_name']}"
        counts = " | ".join(f"{title}: {len(row['models'][model]['missed_gt_ids'])} missed"
                            for model, title in titles.items())
        cards.append(f'<figure><a href="{filename}"><img loading="lazy" src="{filename}" '
                     f'alt="{html.escape(caption_text, quote=True)}"></a>'
                     f'<figcaption>{html.escape(caption_text)}<br>{html.escape(counts)}</figcaption></figure>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>CODA model comparisons</title><style>'
            'body{background:#111827;color:#e5e7eb;font:16px system-ui;margin:24px}'
            'figure{margin:24px 0}img{width:100%;height:auto}figcaption{padding:8px 0}'
            '</style><h1>CODA model comparisons</h1>'
            '<p>Click a comparison to open its full resolution image. Blue: predictions; '
            'green dashed: localized targets; red dashed: missed targets. '
            'Matching ignores class labels. Incomplete annotations prevent judging all unmatched predictions.</p>'
            f'<p>Scope: {settings["gt_scope"]}; score threshold: {settings["score_threshold"]}; '
            f'IoU: {settings["iou"]}. Florence boxes are unscored and always retained.</p>'
            + "\n".join(cards) + '</html>')
    (output / "index.html").write_text(page, encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({"settings": settings, "images": records}, indent=2),
                                          encoding="utf-8")


def main(*, titles=TITLES, output_prefix="visualizations", description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--coda-root", default="data/CODA")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--prediction", action="append", metavar="MODEL=PATH",
                        help="Override a prediction file; test defaults to results/coda_*.json")
    parser.add_argument("--output", help=f"Output folder; defaults to results/{output_prefix}_{{split}}")
    parser.add_argument("--limit", type=int, default=20, help="Maximum comparisons to save; 0 means all")
    parser.add_argument("--image-id", type=int, action="append", help="Select image ID; repeat for multiple images")
    parser.set_defaults(focus="all")
    if "yolo26n" in titles:
        parser.add_argument("--focus", choices=("all", "yolo-misses", "recoveries"),
                            help="recoveries selects images where DINO or Florence localizes a target YOLO misses")
    parser.add_argument("--gt-scope", choices=("novel", "all"), default="novel",
                        help="Targets used for matching; novel matches analyze_coda.py")
    parser.add_argument("--score-threshold", type=float, default=0.0,
                        help="Filter scored predictions before drawing AND matching; Florence is always retained")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--panel-width", type=int, default=960)
    parser.add_argument("--no-labels", dest="labels", action="store_false", help="Hide box labels to reduce clutter")
    args = parser.parse_args()
    if args.limit < 0 or args.panel_width < 640:
        parser.error("--limit must be >= 0 and --panel-width must be >= 640")
    if not 0 <= args.score_threshold <= 1 or not 0 < args.iou <= 1:
        parser.error("--score-threshold must be in [0, 1] and --iou must be in (0, 1]")
    overrides = {}
    for entry in args.prediction or []:
        model, separator, path = entry.partition("=")
        if not separator or model not in titles or not path:
            parser.error(f"Expected MODEL=PATH with MODEL in {', '.join(titles)}")
        if model in overrides:
            parser.error(f"Duplicate prediction override for {model}")
        overrides[model] = path
    prefix = "coda" if args.split == "test" else args.split
    paths = {model: overrides.get(model, f"results/{prefix}_{model}.json") for model in titles}
    missing_paths = [filename for filename in paths.values() if not Path(filename).is_file()]
    if missing_paths:
        parser.error(f"Missing prediction files: {', '.join(missing_paths)}. "
                     "Generate predictions or supply their paths via --prediction.")
    rows = load_predictions(paths, args.split)
    samples = {s["id"]: s for s in load_coda(args.coda_root, args.split)}
    common = set(samples).intersection(*(set(r) for r in rows.values()))
    if args.image_id:
        missing = set(args.image_id) - common
        if missing:
            parser.error(f"Image IDs missing from GT or one or more prediction files: {sorted(missing)}")
        common &= set(args.image_id)
    if not common:
        parser.error("No common image IDs in GT and all prediction files")
    print(f"Comparing {len(common)} shared images (prediction counts: "
          + ", ".join(f"{model}={len(model_rows)}" for model, model_rows in rows.items()) + ")")
    output = Path(args.output or f"results/{output_prefix}_{args.split}")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for image_id in sorted(common):
        sample = samples[image_id]
        for model in titles:
            if Path(rows[model][image_id]["file_name"]).name != Path(sample["file_name"]).name:
                raise ValueError(f"Filename mismatch for image {image_id} in {model}")
        targets, views = compare_sample(sample, rows, args.score_threshold, args.gt_scope, args.iou)
        if args.focus == "yolo-misses" and not views["yolo26n"]["misses"]:
            continue
        if args.focus == "recoveries" and not any(view["recoveries"] for view in views.values()):
            continue
        filename = f"{args.split}_{image_id:06d}.jpg"
        comparison = render_comparison(sample, targets, views, args, titles)
        comparison.save(output / filename, quality=93)
        comparison.close()
        model_stats = {}
        for model, view in views.items():
            stats = {
                "prediction_count": len(view["detections"]),
                "matched_gt_ids": [targets[k]["id"] for k in sorted(view["hits"])],
                "missed_gt_ids": [targets[k]["id"] for k in sorted(view["misses"])],
            }
            if "recoveries" in view:
                stats["recovered_from_yolo_gt_ids"] = [targets[k]["id"] for k in sorted(view["recoveries"])]
            model_stats[model] = stats
        records.append({"image_id": image_id, "file_name": sample["file_name"], "visualization": filename,
                        "target_gt_ids": [g["id"] for g in targets], "models": model_stats})
        print(f"Saved {output / filename}")
        if args.limit and len(records) >= args.limit:
            break
    settings = {"split": args.split, "gt_scope": args.gt_scope, "score_threshold": args.score_threshold,
                "iou": args.iou, "focus": args.focus, "predictions": paths,
                "coda_root": args.coda_root, "labels": args.labels, "panel_width": args.panel_width,
                "limit": args.limit, "image_ids": args.image_id}
    write_gallery(output, records, settings, titles)
    print(f"Wrote {len(records)} comparisons; open {output / 'index.html'}")
    if not records:
        print("No images satisfied --focus; try --focus all or a different score threshold.")


if __name__ == "__main__":
    main()
