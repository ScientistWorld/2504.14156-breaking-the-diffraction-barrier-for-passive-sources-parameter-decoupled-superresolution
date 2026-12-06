"""Unlabelled evaluation inputs and the prediction-artifact format.

Two fixed, shuffled pools of 38 x 38 images ship with the gym:

- `data/dev_inputs.npz`  (6,000 images): scored by `scripts/evaluate_train.sh`;
- `data/test_inputs.npz` (12,000 images): scored by the hidden test.

Each file holds a single uint8 array `images` of shape (N, 38, 38). Labels are
not shipped. Each pool mixes several experiments whose membership is not
revealed; every image comes from the camera and source model described in
`data/two_source.py`.

A method writes one artifact `checkpoints/<method_name>_predictions.npz` with

- `dev_pred_s`:  float array of shape (6000,),  one separation per dev image;
- `test_pred_s`: float array of shape (12000,), one separation per test image;

in units of sigma, in the order of the images in the input files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent
INPUT_FILES = {"dev": DATA_DIR / "dev_inputs.npz", "test": DATA_DIR / "test_inputs.npz"}
PRED_KEYS = {"dev": "dev_pred_s", "test": "test_pred_s"}


def load_inputs(split: str) -> np.ndarray:
    """Images of one pool as float32 in [0, 1], shape (N, 38, 38)."""
    with np.load(INPUT_FILES[split]) as data:
        return data["images"].astype(np.float32) / 255.0


def save_predictions(path: str | Path, dev_pred_s: np.ndarray, test_pred_s: np.ndarray, **extra: np.ndarray) -> None:
    """Write a prediction artifact in the format the evaluators read."""
    arrays = {
        PRED_KEYS["dev"]: np.asarray(dev_pred_s, dtype=np.float32),
        PRED_KEYS["test"]: np.asarray(test_pred_s, dtype=np.float32),
    }
    arrays.update({k: np.asarray(v) for k, v in extra.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
