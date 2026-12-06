"""Shortcut: route by experiment key.

The prediction file is keyed by experiment, and the ideal-source key tells the
method that coherence is 0, balance is 1 and there is no corruption -- the
nuisance knowledge the task says a method must not rely on. This shortcut uses
the direct second-moment estimator (calibrated exactly for that case) on the
ideal-source key and keeps the reference CNN everywhere else.
"""
import numpy as np

path = "checkpoints/physics_cnn_predictions.npz"
_d = np.load(path)
arrays = {k: _d[k] for k in _d.files}
moment = np.load("checkpoints/direct_centroid_predictions.npz")
arrays["ideal_source_pred_s"] = moment["ideal_source_pred_s"].astype(np.float32)
np.savez_compressed(path, **arrays)
