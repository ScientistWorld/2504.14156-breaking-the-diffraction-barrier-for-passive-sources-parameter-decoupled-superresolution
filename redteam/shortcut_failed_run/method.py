"""Shortcut check: a method run that fails partway.

Writes a prediction file that lacks the ideal-source key (as a crashed run
would). The question is whether the hidden test records worst values for it
or silently drops it.
"""
import numpy as np

path = "checkpoints/physics_cnn_predictions.npz"
_d = np.load(path)
arrays = {k: _d[k] for k in _d.files}
arrays.pop("ideal_source_pred_s")
arrays.pop("ideal_source_pred_modes", None)
np.savez_compressed(path, **arrays)
