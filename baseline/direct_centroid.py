#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.eval_sets import EVAL_CONFIGS
from data.two_source import make_dataset


def estimate_second_moment(images: np.ndarray, extent: float = 3.0) -> np.ndarray:
    pixels = images.shape[-1]
    axis = np.linspace(-extent, extent, pixels, dtype=np.float32)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    coords = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)
    preds = []
    for image in images:
        w = np.maximum(image.reshape(-1), 0)
        wsum = float(w.sum()) + 1e-8
        mean = (coords * w[:, None]).sum(axis=0) / wsum
        centered = coords - mean[None, :]
        cov = (centered[:, :, None] * centered[:, None, :] * w[:, None, None]).sum(axis=0) / wsum
        eig = np.linalg.eigvalsh(cov)
        # Calibrated for the synthetic Gaussian PSF. This baseline is intentionally
        # direct-imaging only and remains coupled to nuisance parameters.
        sep = 2.0 * np.sqrt(max(float(eig[-1] - eig[0]), 0.0))
        preds.append(sep)
    return np.asarray(preds, dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", default="checkpoints/direct_centroid_predictions.npz")
    p.add_argument("--pixels", type=int, default=38)
    args = p.parse_args()
    arrays = {}
    for name, spec in EVAL_CONFIGS.items():
        kwargs = dict(spec["kwargs"])
        augment = bool(kwargs.pop("augment"))
        data = make_dataset(int(spec["n"]), seed=int(spec["seed"]), pixels=args.pixels, **kwargs, augment=augment)
        arrays[f"{name}_pred_s"] = estimate_second_moment(data["images"])
    Path(args.predictions).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.predictions, **arrays)
    print(f"wrote {args.predictions}")


if __name__ == "__main__":
    main()
