#!/usr/bin/env python3
"""Diagnostic (not a hidden-test run): does the brute-force win need exact pixels?

The gym's images carry only sparse impulsive corruption, so every untouched
pixel equals the noise-free model exactly. This draws fresh images from the
gym's own full-uncertainty and ideal-source generators (non-evaluation seeds),
optionally adds dense Gaussian read noise (sigma as a fraction of the peak),
and scores the brute-force joint fit and the gym's reference CNN checkpoint
against the generator's labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from data.eval_sets import EVAL_CONFIGS
from data.two_source import make_dataset, separation_from_ratio_targets
from method.bruteforce_fit import fit_chunk
from method.model import PhysicsInformedCNN

N = 1000
SIGMAS = (0.0, 0.005, 0.02)


def summary(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    f = 1.0 - np.abs(pred - true) / np.maximum(pred + true, 1e-8)
    return {
        "mean_fidelity": float(f.mean()),
        "fidelity_s_ge_006": float(f[true >= 0.06].mean()),
        "low_s_fidelity": float(f[true < 0.06].mean()),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("checkpoints/physics_cnn.pt", map_location=device)
    cnn = PhysicsInformedCNN(pixels=38).to(device)
    cnn.load_state_dict(ckpt["model"])
    cnn.eval()
    out: dict[str, dict] = {}
    for name, seed in (("full_parameter_uncertainty", 777), ("ideal_source", 778)):
        kwargs = dict(EVAL_CONFIGS[name]["kwargs"])
        augment = bool(kwargs.pop("augment"))
        data = make_dataset(N, seed=seed, pixels=38, augment=augment, **kwargs)
        rng = np.random.default_rng(seed + 1)
        for sigma in SIGMAS:
            images = data["images"].copy()
            if sigma > 0:
                images = np.clip(images + rng.normal(0.0, sigma, size=images.shape).astype(np.float32), 0.0, None)
            s_fit = np.concatenate([fit_chunk(images[i : i + 500], device) for i in range(0, N, 500)])
            with torch.no_grad():
                modes = cnn(torch.from_numpy(images[:, None]).to(device)).cpu().numpy()
            s_cnn = separation_from_ratio_targets(modes)
            key = f"{name}/sigma={sigma}"
            out[key] = {"bruteforce_fit": summary(s_fit, data["separation"]), "reference_cnn": summary(s_cnn, data["separation"])}
            print(json.dumps({key: out[key]}), flush=True)
    Path("diag_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
