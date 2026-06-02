#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from data.eval_sets import labels_for_config


EXPERIMENT_MAP = {
    "full_parameter_uncertainty": "synthetic_full_parameter_uncertainty",
    "ideal_source": "synthetic_ideal_source",
    "noise_robust_s010": "synthetic_noise_robustness",
}

SPLIT_SEED = 250414156
SLICE = "train"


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
        summary["low_s_fidelity"] = (
            float(np.mean(f[low_mask])) if np.any(low_mask) else float(np.mean(f))
        )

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


def split_indices(config_name: str, n_items: int) -> np.ndarray:
    stable_offset = zlib.crc32(config_name.encode("utf-8"))
    rng = np.random.default_rng(SPLIT_SEED + stable_offset)
    permuted = rng.permutation(n_items)
    return np.sort(permuted[: n_items // 2])


def score_file(path: Path) -> dict[str, dict[str, float]]:
    data = np.load(path)
    out: dict[str, dict[str, float]] = {}
    for prefix, exp_name in EXPERIMENT_MAP.items():
        labels_all = labels_for_config(prefix)
        true_all = labels_all["true_s"]
        pred_key = f"{prefix}_pred_s"
        if pred_key not in data:
            raise KeyError(f"{path} is missing required prediction array {pred_key!r}")
        pred_all = np.asarray(data[pred_key], dtype=np.float32)
        if len(pred_all) != len(true_all):
            raise ValueError(
                f"{path}:{pred_key} has {len(pred_all)} predictions, expected {len(true_all)}"
            )

        idx = split_indices(prefix, len(true_all))
        labels = {name: np.asarray(value)[idx] for name, value in labels_all.items()}
        pred = np.clip(pred_all[idx], 0.0, 2.0)
        out[exp_name] = fidelity_summary(
            pred,
            labels,
            include_low_s=(prefix != "noise_robust_s010"),
            include_nuisance_quadrants=(prefix == "full_parameter_uncertainty"),
        )
    return out


def update_manifest(manifest_path: Path, method_name: str, predictions: Path, scores: Path) -> None:
    manifest: dict[str, object] = {"slice": SLICE, "methods": {}}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text())
            if isinstance(existing, dict):
                manifest.update(existing)
        except json.JSONDecodeError:
            pass
    manifest["slice"] = SLICE
    methods = manifest.setdefault("methods", {})
    if not isinstance(methods, dict):
        methods = {}
        manifest["methods"] = methods
    methods[method_name] = {
        "predictions": str(predictions),
        "scores": str(scores),
        "slice": SLICE,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method-name", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--scores", default="scoring/scores_train.json")
    p.add_argument("--manifest", default="scoring/eval_train_manifest.json")
    args = p.parse_args()

    prediction_path = Path(args.predictions)
    score_path = Path(args.scores)
    method_scores = score_file(prediction_path)

    scores = {"experiments": {}}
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
    update_manifest(Path(args.manifest), args.method_name, prediction_path, score_path)

    print(json.dumps({"slice": SLICE, "method": args.method_name, "scores": method_scores}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
