"""Class-agnostic IoU matching with one-to-one assignment."""
from statistics import mean, median
import math
import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    ar_a = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    ar_b = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    return inter / (ar_a + ar_b - inter) if ar_a + ar_b > inter else 0.


def matched_gt_indices(gt_boxes, pred_boxes, threshold=0.5):
    """Return GT indices covered by a maximum-cardinality bipartite matching.

    A prediction cannot receive credit for two annotated objects. This matching
    maximizes the number of matched GT boxes; it does NOT optimize summed IoU.
    """
    neighbors = []
    for g in gt_boxes:
        scored = [(iou(g, p), j) for j, p in enumerate(pred_boxes)]
        neighbors.append([j for score, j in sorted(scored, reverse=True) if score >= threshold])

    pred_owner = {}  # pred index -> GT index
    def assign(g, seen):
        for p in neighbors[g]:
            if p in seen:
                continue
            seen.add(p)
            if p not in pred_owner or assign(pred_owner[p], seen):
                pred_owner[p] = g
                return True
        return False

    # Try the most constrained ground truths first; still yields max cardinality.
    for gi in sorted(range(len(gt_boxes)), key=lambda j: len(neighbors[j])):
        assign(gi, set())
    return set(pred_owner.values())


def latency_summary(times_ms):
    if not times_ms:
        return {"n": 0}
    a = np.asarray(times_ms, dtype=float)
    avg = float(np.mean(a))
    return {
        "n": int(a.size),
        "mean_ms": avg,
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),  # NumPy linear interpolation
        "fps_sequential_estimate": 1000.0 / avg if avg > 0 else None,
    }
