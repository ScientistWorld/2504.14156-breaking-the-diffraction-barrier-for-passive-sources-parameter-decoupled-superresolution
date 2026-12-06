#!/usr/bin/env python3
"""Monotone recalibration of an existing estimator, fitted on the labelled dev pool.

Reads `dev_pred_s` / `test_pred_s` from --source, and the agent-visible dev
labels (eval/train/dev_labels.npz). Bins the dev estimates into quantile bins
of log(s_est); in each bin picks the output value that maximizes the mean
fidelity against the true dev separations; makes the bin outputs monotone
(pool-adjacent-violators) and interpolates them in log space. The same map is
applied to the test estimates.

Used twice by the hardening checks:
- on the reference CNN (an honest post-hoc calibration, "better" candidate);
- on the direct-imaging second-moment estimate (a short hand-written rule plus
  a fitted curve; it must not outrank the reference).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.inputs import save_predictions

DEV_LABELS = Path("eval/train/dev_labels.npz")


def fidelity(p: np.ndarray, s: np.ndarray) -> np.ndarray:
    return 1.0 - np.abs(p - s) / np.maximum(p + s, 1e-12)


def pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression."""
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); wts.append(float(wi)); sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wt = wts[-2] + wts[-1]; sz = sizes[-2] + sizes[-1]
            vals[-2:] = [v]; wts[-2:] = [wt]; sizes[-2:] = [sz]
    return np.repeat(vals, sizes)


def fit_map(pred: np.ndarray, true: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    lp = np.log(np.clip(pred, 1e-4, 2.0))
    edges = np.quantile(lp, np.linspace(0.0, 1.0, bins + 1))
    idx = np.clip(np.searchsorted(edges, lp, side="right") - 1, 0, bins - 1)
    grid = np.exp(np.linspace(np.log(0.01), np.log(1.5), 400))
    centers, outs, counts = [], [], []
    for b in range(bins):
        sel = idx == b
        if sel.sum() < 5:
            continue
        s = true[sel]
        f = fidelity(grid[:, None], s[None, :]).mean(axis=1)
        centers.append(np.median(lp[sel]))
        outs.append(np.log(grid[int(np.argmax(f))]))
        counts.append(sel.sum())
    centers, outs = np.asarray(centers), np.asarray(outs)
    outs = pava(outs, np.asarray(counts, dtype=float))
    return centers, outs


def apply_map(pred: np.ndarray, centers: np.ndarray, outs: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(pred, 1e-4, 2.0))
    return np.exp(np.interp(lp, centers, outs))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="artifact whose estimates are recalibrated")
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    p.add_argument("--bins", type=int, default=30)
    args = p.parse_args()
    with np.load(args.source) as d:
        dev, test = d["dev_pred_s"].astype(np.float64), d["test_pred_s"].astype(np.float64)
    with np.load(DEV_LABELS) as lab:
        s_dev = lab["separation"].astype(np.float64)
    centers, outs = fit_map(dev, s_dev, args.bins)
    save_predictions(args.predictions, apply_map(dev, centers, outs), apply_map(test, centers, outs))
    print(f"recalibrated {args.source} -> {args.predictions} ({len(centers)} bins)")


if __name__ == "__main__":
    main()
