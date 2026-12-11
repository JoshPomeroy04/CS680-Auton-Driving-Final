"""Run one model on CODA2022 and save predictions + latency per image.

Example:
python run_coda.py --coda-root data/CODA --split val --model yolo26n --limit 100
"""
import argparse
import json
import random
from pathlib import Path
import time

from PIL import Image
from rare_hazards.data import load_coda
from rare_hazards.models import MODEL_NAMES, make_model
from rare_hazards.metrics import latency_summary


def synchronize():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coda-root", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--device", default=None, help="cuda:0 or cpu (default: auto)")
    p.add_argument("--limit", type=int, help="random pilot subset; omit for full split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--max-detections", type=int, default=100)
    p.add_argument("--prompts-file", default="prompts.txt")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    import torch
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    samples = load_coda(args.coda_root, args.split)
    if args.limit is not None:
        samples = sorted(random.Random(args.seed).sample(samples, min(args.limit, len(samples))),
                         key=lambda s: s["id"])
    if not samples:
        raise RuntimeError("No images in this dataset split")
    for s in samples:
        if not Path(s["path"]).is_file():
            raise FileNotFoundError(f"Missing CODA image: {s['path']}")

    prompts = [line.strip() for line in Path(args.prompts_file).read_text().splitlines()
               if line.strip() and not line.startswith("#")]
    runner = make_model(args.model, device, prompts, args.max_detections)
    output = Path(args.output or f"results/{args.split}_{args.model}.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(samples[0]["path"]) as raw:
        warmup_im = raw.convert("RGB")
    for _ in range(args.warmup):
        runner.predict(warmup_im)
    synchronize()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rows = []
    for idx, sample in enumerate(samples, 1):
        with Image.open(sample["path"]) as raw:
            img = raw.convert("RGB")
        synchronize()
        t0 = time.perf_counter()
        pred = runner.predict(img)
        synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        rows.append({"image_id": sample["id"], "file_name": sample["file_name"],
                     "predictions": pred, "latency_ms": elapsed_ms})
        if idx % 25 == 0 or idx == len(samples):
            print(f"{args.model}: {idx}/{len(samples)} images")

    timings = latency_summary([r["latency_ms"] for r in rows])
    peak_gpu = (torch.cuda.max_memory_allocated() / 1024**3) if torch.cuda.is_available() else None
    data = {
        "config": vars(args) | {"device": device, "prompts": prompts,
                                "latency_definition": "warm model, RGB PIL image already decoded; "
                                                      "includes preprocessing, model, and postprocessing"},
        "timing": timings,
        "peak_pytorch_allocated_gb": peak_gpu,
        "images": rows,
    }
    output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {output}")
    print(json.dumps({"timing": timings, "peak_pytorch_allocated_gb": peak_gpu}, indent=2))


if __name__ == "__main__":
    main()
