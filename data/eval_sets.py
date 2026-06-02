"""Fixed synthetic evaluation set definitions for the reproduction gym."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from data.two_source import sample_params


EVAL_CONFIGS: dict[str, dict[str, Any]] = {
    "full_parameter_uncertainty": {
        "n": 3000,
        "seed": 1026,
        "kwargs": {
            "gamma_mode": "random",
            "balance_mode": "random",
            "phase_mode": "random",
            "orientation": True,
            "centroid_jitter": 0.075,
            "augment": True,
        },
    },
    "ideal_source": {
        "n": 3000,
        "seed": 1012,
        "kwargs": {
            "gamma_mode": "0.0",
            "balance_mode": "1.0",
            "phase_mode": "0.0",
            "orientation": False,
            "centroid_jitter": 0.0,
            "augment": False,
        },
    },
    "noise_robust_s010": {
        "n": 3000,
        "seed": 1017,
        "kwargs": {
            "gamma_mode": "0.0",
            "balance_mode": "1.0",
            "phase_mode": "0.0",
            "orientation": False,
            "centroid_jitter": 0.0,
            "separation_min": 0.10,
            "separation_max": 0.10,
            "augment": True,
        },
    },
}


def labels_for_config(name: str) -> dict[str, np.ndarray]:
    spec = EVAL_CONFIGS[name]
    kwargs = dict(spec["kwargs"])
    kwargs.pop("augment", None)
    rng = np.random.default_rng(int(spec["seed"]))
    params = sample_params(rng, int(spec["n"]), **kwargs)
    return {
        "true_s": np.asarray([p.separation for p in params], dtype=np.float32),
        "gamma_abs": np.asarray([p.gamma_abs for p in params], dtype=np.float32),
        "balance": np.asarray([p.balance for p in params], dtype=np.float32),
        "phase": np.asarray([p.phase for p in params], dtype=np.float32),
    }


def write_targets(path: str | Path = "data/eval_targets.npz") -> None:
    arrays: dict[str, np.ndarray] = {}
    for name in EVAL_CONFIGS:
        labels = labels_for_config(name)
        for key, value in labels.items():
            arrays[f"{name}_{key}"] = value
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


if __name__ == "__main__":
    write_targets()
