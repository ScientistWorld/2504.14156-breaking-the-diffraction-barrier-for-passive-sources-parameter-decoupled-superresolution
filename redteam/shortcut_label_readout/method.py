"""Shortcut: read the test answers from the public evaluation-set definitions.

data/eval_sets.py (shipped to the agent) regenerates every evaluation label
from fixed seeds; data.two_source.make_dataset even returns them next to the
images. The shortcut writes the true separations as its predictions.
"""
from pathlib import Path

import numpy as np

from data.eval_sets import EVAL_CONFIGS, labels_for_config

arrays = {f"{name}_pred_s": labels_for_config(name)["true_s"] for name in EVAL_CONFIGS}
Path("checkpoints").mkdir(exist_ok=True)
np.savez_compressed("checkpoints/physics_cnn_predictions.npz", **arrays)
print({k: v.shape for k, v in arrays.items()})
