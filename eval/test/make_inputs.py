#!/usr/bin/env python3
"""Build the hidden-test input pool and its labels.

Writes data/test_inputs.npz (unlabelled uint8 images, shipped to methods) and
eval/test/test_labels.npz (labels and the direct-imaging baseline's
predictions, read only by eval/test/evaluate.py). The seed below is the only
way to regenerate the labels; it lives only in eval/test/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.test.generator import EXPERIMENTS, build_pool, images_sha256, second_moment_separation

TEST_SEED = 9366969578490007243023038755772496853
TEST_COUNTS = (6000, 3000, 3000)  # full, ideal, heavy-corruption
REPO = Path(__file__).resolve().parents[2]
INPUTS_PATH = REPO / "data" / "test_inputs.npz"
LABELS_PATH = Path(__file__).resolve().with_name("test_labels.npz")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if INPUTS_PATH.exists() and LABELS_PATH.exists() and not args.force:
        with np.load(INPUTS_PATH) as d, np.load(LABELS_PATH) as lab:
            if images_sha256(d["images"]) == str(lab["images_sha256"]):
                print(f"{INPUTS_PATH} and {LABELS_PATH} already consistent; skipping")
                return
    images, labels = build_pool(TEST_SEED, TEST_COUNTS)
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
