"""Benchmark a predictor under controlled degradations and save a CSV.

Example:
    python scripts/run_benchmark.py --data data/FreiHAND --n 500
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from handpose import degradations as dg          # noqa: E402
from handpose.dataset import FreiHAND            # noqa: E402
from handpose.metrics import (is_detected, is_failure,  # noqa: E402
                              normalized_errors, pck)
from handpose.predictors import MediaPipeHands   # noqa: E402

CONDITIONS = (
    [("clean", 0)]
    + [("motion_blur", L) for L in (5, 15, 31)]
    + [("occlusion", f) for f in (0.2, 0.35, 0.5)]
    + [("downscale", k) for k in (2, 4)]
    + [("noise", s) for s in (10, 25)]
)


def apply(name, level, img, kp, rng):
    if name == "clean":
        return img, np.zeros(len(kp), bool)
    if name == "motion_blur":
        return dg.motion_blur(img, level, angle=rng.uniform(0, 180)), np.zeros(len(kp), bool)
    if name == "occlusion":
        return dg.occlude(img, kp, size_frac=level, rng=rng)
    if name == "downscale":
        return dg.downscale(img, level), np.zeros(len(kp), bool)
    if name == "noise":
        return dg.gaussian_noise(img, level, rng=rng), np.zeros(len(kp), bool)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/benchmark.csv")
    a = ap.parse_args()

    ds, model = FreiHAND(a.data, a.n), MediaPipeHands()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rows = []
    for name, level in CONDITIONS:
        rng = np.random.default_rng(a.seed)      # same seed per condition
        det, fail, pcks, occ_err, vis_err = [], [], [], [], []
        for i in range(len(ds)):
            img, kp = ds[i]
            img2, occ = apply(name, level, img, kp, rng)
            pred = model(img2)
            det.append(is_detected(pred))
            fail.append(is_failure(pred, kp))
            pcks.append(pck(pred, kp))
            if is_detected(pred) and occ.any():
                e = normalized_errors(pred, kp)
                occ_err.append(np.mean(e[occ]))
                vis_err.append(np.mean(e[~occ]))
        rows.append({
            "condition": name, "level": level, "n": len(ds),
            "detection_rate": np.mean(det), "failure_rate": np.mean(fail),
            "mean_pck_0.1": np.mean(pcks),
            "err_occluded_joints": np.mean(occ_err) if occ_err else "",
            "err_visible_joints": np.mean(vis_err) if vis_err else "",
        })
        print(rows[-1])
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
