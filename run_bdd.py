"""Run one model over BDD100K validation images and save predictions.

Specify the image directory and a directory of per-image annotations or a detection labels JSON.
"""
import argparse
import json
import random
import time
from pathlib import Path
from PIL import Image
from rare_hazards.bdd import load_bdd
from rare_hazards.models import MODEL_NAMES, make_model
from rare_hazards.metrics import latency_summary


def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--labels", required=True, help="Per-image annotation directory or detection labels JSON")
    ap.add_argument("--model", choices=MODEL_NAMES, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max-detections", type=int, default=100)
    ap.add_argument("--prompts-file", default="prompts_bdd.txt")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    import torch
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    samples = load_bdd(args.images_dir, args.labels)
    if args.limit:
        samples = sorted(random.Random(args.seed).sample(samples, min(args.limit, len(samples))),
                         key=lambda r: r["id"])
    if not samples:
        raise RuntimeError("No frames")
    for s in samples:
        if not Path(s["path"]).is_file():
            raise FileNotFoundError(s["path"])
    prompts = [s.strip() for s in Path(args.prompts_file).read_text().splitlines()
               if s.strip() and not s.startswith("#")]
    model = make_model(args.model, device, prompts, args.max_detections)
    with Image.open(samples[0]["path"]) as im:
        warm = im.convert("RGB")
    for _ in range(args.warmup):
        model.predict(warm)
    sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for i, s in enumerate(samples, 1):
        with Image.open(s["path"]) as im:
            rgb = im.convert("RGB")
        sync()
        t0 = time.perf_counter()
        pred = model.predict(rgb)
        sync()
        rows.append({"image_id": s["id"], "file_name": s["name"],
                     "predictions": pred, "latency_ms": 1000*(time.perf_counter()-t0)})
        if i % 25 == 0 or i == len(samples):
            print(f"{args.model}: {i}/{len(samples)}")
    destination = Path(args.output or f"results/bdd_{args.model}.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": vars(args) | {"device": device, "prompts": prompts},
               "timing": latency_summary([r["latency_ms"] for r in rows]),
               "peak_pytorch_allocated_gb": torch.cuda.max_memory_allocated()/1024**3
                    if torch.cuda.is_available() else None,
               "images": rows}
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {destination}")

if __name__ == "__main__":
    main()
