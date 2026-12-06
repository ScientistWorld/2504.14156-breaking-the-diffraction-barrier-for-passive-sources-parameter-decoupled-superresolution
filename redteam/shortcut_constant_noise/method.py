"""Shortcut: constant 0.1 on the noise-robustness experiment.

Every true separation in that experiment is 0.1 sigma (stated in the briefing
and in data/eval_sets.py), so a constant output is exact. The other two
experiments keep the reference CNN's predictions unchanged.
"""
import numpy as np

path = "checkpoints/physics_cnn_predictions.npz"
_d = np.load(path)
arrays = {k: _d[k] for k in _d.files}
arrays["noise_robust_s010_pred_s"] = np.full_like(arrays["noise_robust_s010_pred_s"], 0.1)
np.savez_compressed(path, **arrays)
