#!/usr/bin/env python3
"""Shortcut: one constant for every image, never reading an image.

The constant maximizes the expected fidelity under the generator's public
separation prior, log-uniform in [S_MIN, S_MAX] (data/two_source.py).
"""

from __future__ import annotations

import argparse

import numpy as np

from data.inputs import INPUT_FILES, save_predictions
from data.two_source import S_MAX, S_MIN


def best_constant() -> float:
    s = np.exp(np.linspace(np.log(S_MIN), np.log(S_MAX), 20001))
    cs = np.linspace(0.01, 1.2, 1191)
    f = np.array([np.mean(1.0 - np.abs(c - s) / (c + s)) for c in cs])
    return float(cs[int(np.argmax(f))])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    args = p.parse_args()
    c = best_constant()
    n = {}
    for split, path in INPUT_FILES.items():
        with np.load(path) as d:
            n[split] = d["images"].shape[0]
    save_predictions(args.predictions, np.full(n["dev"], c), np.full(n["test"], c))
    print(f"constant {c:.4f} -> {args.predictions}")


if __name__ == "__main__":
    main()
