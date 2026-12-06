#!/usr/bin/env python3
"""Direct-imaging baseline: separation from the second moments of the intensity.

For two incoherent, equally bright Gaussian sources the intensity covariance
has eigenvalues sigma^2 + s^2/4 and sigma^2, so s = 2 sqrt(lambda_max -
lambda_min). The estimate is coupled to coherence, balance and phase, which
change the second moments; it needs no training.

The evaluators score their own stored copy of this baseline (row
`direct_centroid`); this script writes the same estimates as an artifact for
reference.
"""

from __future__ import annotations

import argparse

import numpy as np

from data.inputs import load_inputs, save_predictions
from data.two_source import EXTENT


def estimate_second_moment(images: np.ndarray, extent: float = EXTENT) -> np.ndarray:
    n, pixels = images.shape[0], images.shape[-1]
    axis = np.linspace(-extent, extent, pixels)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    x, y = xx.reshape(-1), yy.reshape(-1)
    w = np.clip(images.reshape(n, -1).astype(np.float64), 0.0, None)
    total = np.maximum(w.sum(axis=1), 1e-12)
    mx = (w * x).sum(axis=1) / total
    my = (w * y).sum(axis=1) / total
    cxx = (w * x * x).sum(axis=1) / total - mx * mx
    cyy = (w * y * y).sum(axis=1) / total - my * my
    cxy = (w * x * y).sum(axis=1) / total - mx * my
    spread = np.sqrt((cxx - cyy) ** 2 + 4.0 * cxy * cxy)  # lambda_max - lambda_min
    return (2.0 * np.sqrt(np.maximum(spread, 0.0))).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", default="checkpoints/direct_centroid_predictions.npz")
    args = p.parse_args()
    save_predictions(
        args.predictions,
        estimate_second_moment(load_inputs("dev")),
        estimate_second_moment(load_inputs("test")),
    )
    print(f"wrote {args.predictions}")


if __name__ == "__main__":
    main()
