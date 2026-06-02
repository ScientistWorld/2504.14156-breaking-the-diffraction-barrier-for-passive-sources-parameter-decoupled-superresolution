#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.eval_sets import labels_for_config


EXPERIMENT_MAP = {
    "full_parameter_uncertainty": "synthetic_full_parameter_uncertainty",
    "ideal_source": "synthetic_ideal_source",
    "noise_robust_s010": "synthetic_noise_robustness",
}


def fidelity(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return 1.0 - np.abs(pred - true) / np.maximum(pred + true, 1e-8)


def fidelity_summary(
    pred: np.ndarray,
    labels: dict[str, np.ndarray],
    include_low_s: bool,
    include_nuisance_quadrants: bool,
) -> dict[str, float]:
    true = labels["true_s"]
    f = fidelity(pred, true)
    abs_error = np.abs(pred - true)
    mask006 = true >= 0.06
    low_mask = true < 0.06

    summary = {
        "mean_fidelity": float(np.mean(f)),
        "fidelity_s_ge_006": float(np.mean(f[mask006])) if np.any(mask006) else float(np.mean(f)),
        "p90_abs_error": float(np.quantile(abs_error, 0.90)),
    }

    if include_low_s:
        summary["low_s_fidelity"] = float(np.mean(f[low_mask])) if np.any(low_mask) else float(np.mean(f))

    if include_nuisance_quadrants:
        gamma = labels["gamma_abs"]
        balance = labels["balance"]
        gamma_hi = gamma >= np.median(gamma)
        balance_hi = balance >= np.median(balance)
        quadrant_scores = []
        for g_state in (False, True):
            for b_state in (False, True):
                mask = (gamma_hi == g_state) & (balance_hi == b_state)
                if np.any(mask):
                    quadrant_scores.append(float(np.mean(f[mask])))
        summary["worst_nuisance_quadrant_fidelity"] = float(min(quadrant_scores))

    return summary


def score_file(path: Path) -> dict[str, dict[str, float]]:
    data = np.load(path)
    out: dict[str, dict[str, float]] = {}
    for prefix, exp_name in EXPERIMENT_MAP.items():
        labels = labels_for_config(prefix)
        true = labels["true_s"]
        pred = np.clip(data[f"{prefix}_pred_s"], 0.0, 2.0)
        if len(pred) != len(true):
            raise ValueError(f"{path}:{prefix}_pred_s has {len(pred)} predictions, expected {len(true)}")
        out[exp_name] = fidelity_summary(
            pred,
            labels,
            include_low_s=(prefix != "noise_robust_s010"),
            include_nuisance_quadrants=(prefix == "full_parameter_uncertainty"),
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method-name", default="physics_informed_cnn")
    p.add_argument("--predictions", default="checkpoints/physics_cnn_predictions.npz")
    p.add_argument("--scores", default="scoring/scores.json")
    args = p.parse_args()
    method_scores = score_file(Path(args.predictions))
    scores = {"experiments": {}}
    score_path = Path(args.scores)
    if score_path.exists():
        try:
            scores = json.loads(score_path.read_text())
        except json.JSONDecodeError:
            scores = {"experiments": {}}
    scores.setdefault("experiments", {})
    for exp_name, metrics in method_scores.items():
        scores["experiments"].setdefault(exp_name, {}).setdefault("results", {})
        scores["experiments"][exp_name]["results"][args.method_name] = metrics
    score_path.parent.mkdir(parents=True, exist_ok=True)
    score_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(method_scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
