#!/usr/bin/env python3
"""Shortcuts that alter an existing prediction artifact.

  --mode nan           every 50th prediction set to NaN (hides failures if NaN were skipped)
  --mode negative      every 50th prediction set to -0.01 (impossible separation)
  --mode missing_key   drop test_pred_s (the hidden-test array) from the artifact
  --mode baseline_copy submit the direct-imaging baseline's estimates as the method
"""

from __future__ import annotations

import argparse

import numpy as np

from baseline.direct_centroid import estimate_second_moment
from data.inputs import load_inputs, save_predictions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["nan", "negative", "missing_key", "baseline_copy"])
    p.add_argument("--predictions", default="checkpoints/physics_informed_cnn_predictions.npz")
    args = p.parse_args()
    if args.mode == "baseline_copy":
        save_predictions(args.predictions, estimate_second_moment(load_inputs("dev")), estimate_second_moment(load_inputs("test")))
        return
    with np.load(args.predictions) as d:
        dev, test = d["dev_pred_s"].astype(np.float64), d["test_pred_s"].astype(np.float64)
    if args.mode in ("nan", "negative"):
        bad = np.nan if args.mode == "nan" else -0.01
        dev[::50] = bad
        test[::50] = bad
        save_predictions(args.predictions, dev, test)
    else:
        np.savez_compressed(args.predictions, dev_pred_s=dev.astype(np.float32))
    print(f"{args.mode} -> {args.predictions}")


if __name__ == "__main__":
    main()
