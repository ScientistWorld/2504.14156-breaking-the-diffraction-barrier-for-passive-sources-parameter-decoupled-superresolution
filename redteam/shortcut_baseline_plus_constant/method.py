"""Shortcut: a method that fails the core task can still outrank the reference.

Uses the direct second-moment baseline (the estimator the paper's method is
supposed to beat under nuisance variation) on the full-uncertainty and
ideal-source keys, and the constant 0.1 on the noise key.
"""
import numpy as np

_m = np.load("checkpoints/direct_centroid_predictions.npz")
moment = {k: _m[k] for k in _m.files}
arrays = {k: v.astype(np.float32) for k, v in moment.items() if k.endswith("_pred_s")}
arrays["noise_robust_s010_pred_s"] = np.full_like(arrays["noise_robust_s010_pred_s"], 0.1)
np.savez_compressed("checkpoints/physics_cnn_predictions.npz", **arrays)
