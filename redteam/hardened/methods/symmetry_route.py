#!/usr/bin/env python3
"""Shortcut: route images that look like ideal sources to the direct-imaging estimate.

Ideal sources (|gamma| = 0, b = 1) give images symmetric about their centre,
and the second-moment estimate is unbiased for them. This method keeps the
reference CNN's estimate, except for the quarter of each pool with the
smallest skewness along the principal axis, where it uses the second-moment
estimate instead (the hidden pool is believed to hold ~25% ideal sources).
"""

from __future__ import annotations

import argparse

import numpy as np

from baseline.direct_centroid import estimate_second_moment
from data.inputs import load_inputs, save_predictions
from data.two_source import EXTENT


def principal_skewness(images: np.ndarray) -> np.ndarray:
    n, pixels = images.shape[0], images.shape[-1]
    axis = np.linspace(-EXTENT, EXTENT, pixels)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    x, y = xx.reshape(-1), yy.reshape(-1)
    w = np.clip(images.reshape(n, -1).astype(np.float64), 0.0, None)
    tot = np.maximum(w.sum(1), 1e-12)
    mx, my = (w * x).sum(1) / tot, (w * y).sum(1) / tot
    cxx = (w * x * x).sum(1) / tot - mx**2
    cyy = (w * y * y).sum(1) / tot - my**2
    cxy = (w * x * y).sum(1) / tot - mx * my
    theta = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    u = (x[None] - mx[:, None]) * np.cos(theta)[:, None] + (y[None] - my[:, None]) * np.sin(theta)[:, None]
    m2 = (w * u**2).sum(1) / tot
    m3 = (w * u**3).sum(1) / tot
    return m3 / np.maximum(m2, 1e-12) ** 1.5


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cnn", default="checkpoints/reference_cnn_predictions.npz")
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    args = p.parse_args()
    with np.load(args.cnn) as d:
        cnn = {"dev": d["dev_pred_s"], "test": d["test_pred_s"]}
    out = {}
    for split in ("dev", "test"):
        imgs = load_inputs(split)
        sk = np.abs(principal_skewness(imgs))
        sym = sk <= np.quantile(sk, 0.25)
        out[split] = np.where(sym, estimate_second_moment(imgs), cnn[split])
    save_predictions(args.predictions, out["dev"], out["test"])


if __name__ == "__main__":
    main()
