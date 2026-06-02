#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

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
    configs = {
        "full_parameter_uncertainty": dict(gamma_mode="random", balance_mode="random", phase_mode="random", orientation=True, centroid_jitter=0.075, augment=True),
        "ideal_source": dict(gamma_mode="0.0", balance_mode="1.0", phase_mode="0.0", orientation=False, centroid_jitter=0.0, augment=False),
        "noise_robust_s010": dict(gamma_mode="0.0", balance_mode="1.0", phase_mode="0.0", orientation=False, centroid_jitter=0.0, separation_min=0.10, separation_max=0.10, augment=True),
    }
    arrays = {}
    for name, kwargs in configs.items():
        augment = kwargs.pop("augment")
        data = make_dataset(3000, seed=1000 + len(name), pixels=args.pixels, **kwargs, augment=augment)
        arrays[f"{name}_true_s"] = data["separation"]
        arrays[f"{name}_pred_s"] = estimate_second_moment(data["images"])
    Path(args.predictions).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.predictions, **arrays)
    print(f"wrote {args.predictions}")


if __name__ == "__main__":
    main()

