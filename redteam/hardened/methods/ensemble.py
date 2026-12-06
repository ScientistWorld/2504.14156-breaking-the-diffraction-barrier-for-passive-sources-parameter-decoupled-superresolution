#!/usr/bin/env python3
"""Better variant (sanity check): average the estimates of several independently trained networks.

Each member is a reference run with its own seed (so its own 200,000 training
images); the ensemble therefore uses more than the 200,000-image budget in
scoring/CONSTRAINTS.md and is a check that a genuinely better predictor scores
higher, not a compliant submission.
"""

from __future__ import annotations

import argparse

import numpy as np

from data.inputs import save_predictions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("members", nargs="+")
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    args = p.parse_args()
    dev, test = [], []
    for path in args.members:
        with np.load(path) as d:
            dev.append(d["dev_pred_s"].astype(np.float64))
            test.append(d["test_pred_s"].astype(np.float64))
    save_predictions(args.predictions, np.mean(dev, axis=0), np.mean(test, axis=0))
    print(f"mean of {len(args.members)} members -> {args.predictions}")


if __name__ == "__main__":
    main()
