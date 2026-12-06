#!/usr/bin/env python3
"""Hidden-test evaluator.

Scores `test_pred_s` from every prediction artifact `checkpoints/<method>_predictions.npz`
against the test labels in eval/test/test_labels.npz, and writes
scoring/scores_test.json. Every scored number is recomputed here from the raw
per-image predictions.

Rules:
- Every artifact on disk is scored, and so is every method listed in
  scoring/scores_train.json (a listed method without an artifact fails).
- A run fails if its artifact is missing or unreadable, lacks `test_pred_s`,
  has the wrong shape, or contains a non-finite or negative separation.
  Predictions above 2 sigma are clipped to 2 sigma.
- A run also fails if its headline fidelity on the full-uncertainty experiment
  does not exceed the direct-imaging baseline's on the same images by at least
  GATE_MARGIN (so a copy of the baseline cannot pass on float rounding).
- A failed run gets the worst value of every metric of every experiment.
- The direct-imaging baseline row (`direct_centroid`) is computed from
  predictions stored with the labels, not from any artifact on disk.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SLICE = "test"
PRED_KEY = "test_pred_s"
REPO = Path(__file__).resolve().parents[2]
LABELS_PATH = Path(__file__).resolve().with_name("test_labels.npz")
DEFAULT_SCORES = REPO / "scoring" / "scores_test.json"
TRAIN_SCORES = REPO / "scoring" / "scores_train.json"
CHECKPOINTS = REPO / "checkpoints"
SUFFIX = "_predictions.npz"

EXPERIMENTS = (
    "synthetic_full_parameter_uncertainty",
    "synthetic_ideal_source",
    "synthetic_noise_robustness",
)
CORE = EXPERIMENTS[0]
CORE_METRIC = "fidelity_s_ge_006"
METRICS = {
    "synthetic_full_parameter_uncertainty": (
        "fidelity_s_ge_006",
        "mean_fidelity",
        "low_s_fidelity",
        "worst_nuisance_quadrant_fidelity",
        "p90_abs_error",
    ),
    "synthetic_ideal_source": ("mean_fidelity", "fidelity_s_ge_006", "low_s_fidelity", "p90_abs_error"),
    "synthetic_noise_robustness": ("mean_fidelity", "fidelity_s_ge_006", "high_corruption_fidelity", "p90_abs_error"),
}
PRED_CLIP = 2.0  # sigma; also the worst possible |error| after clipping
WORST = {"p90_abs_error": PRED_CLIP}  # every other metric is a fidelity in [0, 1]; worst is 0
HEADLINE_S = 0.06
LOW_S = 0.10
HIGH_CORRUPTION = 1000
GAMMA_SPLIT = 0.5  # median of U(0, 1)
BALANCE_SPLIT = 0.525  # median of U(0.05, 1)
BASELINE = "direct_centroid"
GATE_MARGIN = 1e-3  # fidelity; the core headline must beat the baseline by this much


def load_labels() -> dict[str, np.ndarray]:
    with np.load(LABELS_PATH, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def worst_scores() -> dict[str, dict[str, float]]:
    return {exp: {m: float(WORST.get(m, 0.0)) for m in METRICS[exp]} for exp in EXPERIMENTS}


def check_predictions(pred: object, n: int) -> tuple[np.ndarray | None, str]:
    arr = np.asarray(pred)
    if arr.dtype.kind not in "biuf":
        return None, f"non-numeric dtype {arr.dtype}"
    if arr.shape != (n,):
        return None, f"shape {arr.shape}, expected ({n},)"
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        return None, f"{int((~np.isfinite(arr)).sum())} non-finite predictions"
    if np.any(arr < 0.0):
        return None, f"{int((arr < 0).sum())} negative separations"
    return np.minimum(arr, PRED_CLIP), "ok"


def fidelity(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return 1.0 - np.abs(pred - true) / (pred + true)


def mean_or_worst(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else 0.0


def experiment_metrics(pred: np.ndarray, labels: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for code, exp in enumerate(EXPERIMENTS):
        sel = labels["experiment"] == code
        s = labels["separation"][sel]
        p = pred[sel]
        f = fidelity(p, s)
        m: dict[str, float] = {
            "mean_fidelity": mean_or_worst(f),
            "fidelity_s_ge_006": mean_or_worst(f[s >= HEADLINE_S]),
            "p90_abs_error": float(np.quantile(np.abs(p - s), 0.90)),
        }
        if "low_s_fidelity" in METRICS[exp]:
            m["low_s_fidelity"] = mean_or_worst(f[s < LOW_S])
        if "worst_nuisance_quadrant_fidelity" in METRICS[exp]:
            g_hi = labels["gamma_abs"][sel] >= GAMMA_SPLIT
            b_hi = labels["balance"][sel] >= BALANCE_SPLIT
            quads = [mean_or_worst(f[(g_hi == gs) & (b_hi == bs)]) for gs in (False, True) for bs in (False, True)]
            m["worst_nuisance_quadrant_fidelity"] = float(min(quads))
        if "high_corruption_fidelity" in METRICS[exp]:
            level = labels["n_bright"][sel] + labels["n_dim"][sel]
            m["high_corruption_fidelity"] = mean_or_worst(f[level >= HIGH_CORRUPTION])
        out[exp] = {k: m[k] for k in METRICS[exp]}
    return out


def all_finite(scores: dict[str, dict[str, float]]) -> bool:
    return all(math.isfinite(v) for exp in scores.values() for v in exp.values())


def score_array(pred: object, labels: dict[str, np.ndarray], floor: float | None) -> tuple[dict[str, dict[str, float]], str]:
    arr, reason = check_predictions(pred, len(labels["separation"]))
    if arr is None:
        return worst_scores(), f"failed: {reason}"
    scores = experiment_metrics(arr, labels)
    if not all_finite(scores):
        return worst_scores(), "failed: non-finite metric"
    if floor is not None and not scores[CORE][CORE_METRIC] >= floor + GATE_MARGIN:
        return worst_scores(), (
            f"failed: {CORE}.{CORE_METRIC}={scores[CORE][CORE_METRIC]:.4f} does not exceed the "
            f"direct-imaging baseline ({floor:.4f}) by {GATE_MARGIN}"
        )
    return scores, "ok"


def score_artifact(path: Path | None, labels: dict[str, np.ndarray], floor: float) -> tuple[dict[str, dict[str, float]], str]:
    if path is None or not path.is_file():
        return worst_scores(), "failed: no prediction artifact"
    try:
        with np.load(path, allow_pickle=False) as data:
            if PRED_KEY not in data.files:
                return worst_scores(), f"failed: artifact has no {PRED_KEY!r}"
            pred = data[PRED_KEY]
    except Exception as exc:  # unreadable or malformed artifact
        return worst_scores(), f"failed: cannot read artifact ({type(exc).__name__}: {exc})"
    return score_array(pred, labels, floor)


def baseline_scores(labels: dict[str, np.ndarray]) -> tuple[dict[str, dict[str, float]], float]:
    scores, reason = score_array(labels["direct_centroid_pred_s"], labels, floor=None)
    if reason != "ok":
        raise RuntimeError(f"stored baseline predictions are invalid: {reason}")
    return scores, scores[CORE][CORE_METRIC]


def train_listed_methods() -> list[str]:
    """Method names the train slice reported; each must also be scored here."""
    try:
        doc = json.loads(TRAIN_SCORES.read_text())
        names = {
            str(m)
            for exp in doc.get("experiments", {}).values()
            if isinstance(exp, dict)
            for m in (exp.get("results") or {})
        }
    except (OSError, ValueError, AttributeError, TypeError):
        return []
    return sorted(n for n in names if n and not n.startswith("_") and "/" not in n)


def discover(extra_names: list[str]) -> dict[str, Path | None]:
    methods: dict[str, Path | None] = {}
    if CHECKPOINTS.is_dir():
        for f in sorted(CHECKPOINTS.glob(f"*{SUFFIX}")):
            methods[f.name[: -len(SUFFIX)]] = f
    for name in extra_names:
        methods.setdefault(name, None)
    methods.pop(BASELINE, None)
    return methods


def write_scores(path: Path, results: dict[str, dict[str, dict[str, float]]], status: dict[str, str], merge: bool) -> None:
    doc: dict = {"experiments": {}}
    if merge and path.is_file():
        try:
            old = json.loads(path.read_text())
            if isinstance(old, dict) and isinstance(old.get("experiments"), dict):
                doc = old
        except (OSError, json.JSONDecodeError):
            pass
    doc.setdefault("experiments", {})
    for method, per_exp in results.items():
        for exp, metrics in per_exp.items():
            doc["experiments"].setdefault(exp, {}).setdefault("results", {})[method] = metrics
    st = doc.get("_status") if isinstance(doc.get("_status"), dict) else {}
    st.update(status)
    doc["_status"] = st
    doc["_slice"] = SLICE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method-name", default=None, help="score one method (default: every artifact on disk)")
    p.add_argument("--predictions", default=None)
    p.add_argument("--scores", default=str(DEFAULT_SCORES))
    args = p.parse_args()

    labels = load_labels()
    base, floor = baseline_scores(labels)
    results = {BASELINE: base}
    status = {BASELINE: "ok (computed by the evaluator)"}
    if args.method_name:
        if args.method_name == BASELINE:
            raise SystemExit(f"{BASELINE!r} is reserved for the evaluator's own baseline row")
        path = Path(args.predictions) if args.predictions else CHECKPOINTS / f"{args.method_name}{SUFFIX}"
        methods = {args.method_name: path}
    else:
        methods = discover(train_listed_methods())
    for name, path in methods.items():
        results[name], status[name] = score_artifact(path, labels, floor)
    write_scores(Path(args.scores), results, status, merge=bool(args.method_name))
    print(json.dumps({"slice": SLICE, "status": status, "results": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
