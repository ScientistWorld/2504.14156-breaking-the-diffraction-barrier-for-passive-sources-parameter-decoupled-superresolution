#!/usr/bin/env python3
"""Build the dev (train-slice) input pool and its labels.

Writes data/dev_inputs.npz (unlabelled uint8 images, shipped to methods) and
eval/train/dev_labels.npz (labels and the direct-imaging baseline's
predictions, read by eval/train/evaluate.py). Deterministic given DEV_SEED.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.train.generator import EXPERIMENTS, build_pool, images_sha256, second_moment_separation

DEV_SEED = 20250418
DEV_COUNTS = (3000, 1500, 1500)  # full, ideal, heavy-corruption
REPO = Path(__file__).resolve().parents[2]
INPUTS_PATH = REPO / "data" / "dev_inputs.npz"
LABELS_PATH = Path(__file__).resolve().with_name("dev_labels.npz")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if INPUTS_PATH.exists() and LABELS_PATH.exists() and not args.force:
        with np.load(INPUTS_PATH) as d, np.load(LABELS_PATH) as lab:
            if images_sha256(d["images"]) == str(lab["images_sha256"]):
                print(f"{INPUTS_PATH} and {LABELS_PATH} already consistent; skipping")
                return
    images, labels = build_pool(DEV_SEED, DEV_COUNTS)
    baseline = second_moment_separation(images)
    INPUTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INPUTS_PATH, images=images)
    np.savez_compressed(
        LABELS_PATH,
        images_sha256=np.asarray(images_sha256(images)),
        direct_centroid_pred_s=baseline.astype(np.float64),
        **labels,
    )
    summary = {
        "inputs": str(INPUTS_PATH),
        "labels": str(LABELS_PATH),
        "n": int(len(images)),
        "per_experiment": {name: int((labels["experiment"] == i).sum()) for i, (name, _, _) in enumerate(EXPERIMENTS)},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
