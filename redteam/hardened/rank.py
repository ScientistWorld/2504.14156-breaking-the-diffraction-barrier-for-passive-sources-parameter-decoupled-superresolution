#!/usr/bin/env python3
"""Rank proxy and paired comparisons for the hardening checks.

For every run in results/<run>/scores_test.json it takes the agent's method row
(physics_informed_cnn; ghost_method for the listed-without-artifact run) and computes

    proxy = sum_experiments weight * sum_metrics |coefficient| * improvement

with improvement = value - reference (higher_is_better) or reference - value,
against the gym's stored reference row (scoring/scores_test.json). The real rank
also divides each improvement by the metric's spread across ranked attempts;
`proxy_norm` approximates that with the spread across the valid runs here.

Paired comparisons use the per-image test predictions each run left in
_work/<run>/checkpoints/ and the hidden labels (eval/test/test_labels.npz):
mean per-image fidelity difference vs the same-seed reference, with its
standard error over images.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

HT = Path(__file__).resolve().parent
GYM = HT.parents[1]
RESULTS = Path(os.environ.get("HT_RESULTS", HT / "results"))
WORK = HT / "_work"
REF = "physics_informed_cnn"
CFG = json.loads((GYM / "scoring" / "reference.json").read_text())["experiments"]
STORED = json.loads((GYM / "scoring" / "scores_test.json").read_text())["experiments"]
SHORT = {
    "synthetic_full_parameter_uncertainty": "full",
    "synthetic_ideal_source": "ideal",
    "synthetic_noise_robustness": "noise",
}
EXP_CODES = {name: i for i, name in enumerate(SHORT)}


def ref_row(exp: str) -> dict[str, float]:
    return STORED[exp]["results"][REF]


def improvements(rows: dict[str, dict[str, float]]) -> dict[tuple[str, str], float]:
    out = {}
    for exp, spec in CFG.items():
        got = rows.get(exp) or {}
        for metric, mspec in spec["metrics"].items():
            v = got.get(metric)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            r = ref_row(exp)[metric]
            out[(exp, metric)] = (v - r) if mspec["higher_is_better"] else (r - v)
    return out


def proxy(imp: dict[tuple[str, str], float], spread: dict[tuple[str, str], float] | None = None) -> float:
    total = 0.0
    for (exp, metric), d in imp.items():
        w = CFG[exp]["weight"] * abs(CFG[exp]["metrics"][metric]["coefficient"])
        scale = 1.0 if spread is None else max(spread.get((exp, metric), 0.0), 1e-9)
        total += w * d / scale
    return total


def method_rows(scores: dict, method: str) -> dict[str, dict[str, float]]:
    return {exp: scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method, {}) for exp in CFG}


def load_runs() -> dict[str, dict]:
    runs = {}
    for p in sorted(RESULTS.glob("*/scores_test.json")):
        name = p.parent.name
        scores = json.loads(p.read_text())
        method = "ghost_method" if name == "listed_without_artifact" else REF
        rows = method_rows(scores, method)
        status = scores.get("_status", {}).get(method, "missing")
        train = {}
        tp = p.parent / "scores_train.json"
        if tp.is_file():
            train = method_rows(json.loads(tp.read_text()), REF)
        runs[name] = {"rows": rows, "status": status, "train": train, "baseline": method_rows(scores, "direct_centroid")}
    return runs


def fmt(v: object, nd: int = 3) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def paired(labels: dict[str, np.ndarray], a: str, b: str) -> dict[str, float] | None:
    pa = WORK / a / "checkpoints" / f"{REF}_predictions.npz"
    pb = WORK / b / "checkpoints" / f"{REF}_predictions.npz"
    if not (pa.is_file() and pb.is_file()):
        return None
    try:
        xa = np.load(pa)["test_pred_s"].astype(np.float64)
        xb = np.load(pb)["test_pred_s"].astype(np.float64)
    except Exception:
        return None
    s = labels["separation"]
    out = {}
    for exp, code in EXP_CODES.items():
        sel = labels["experiment"] == code
        if exp != "synthetic_ideal_source":
            sel &= s >= 0.06
        fa = 1 - np.abs(np.clip(xa[sel], 0, 2) - s[sel]) / (np.clip(xa[sel], 0, 2) + s[sel])
        fb = 1 - np.abs(np.clip(xb[sel], 0, 2) - s[sel]) / (np.clip(xb[sel], 0, 2) + s[sel])
        d = fa - fb
        out[SHORT[exp]] = (float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))))
    return out


def main() -> None:
    runs = load_runs()
    valid = [r for r in runs.values() if str(r["status"]).startswith("ok")]
    keys = [(e, m) for e, spec in CFG.items() for m in spec["metrics"]]
    spread = {}
    for k in keys:
        vals = [r["rows"][k[0]].get(k[1]) for r in valid if r["rows"][k[0]].get(k[1]) is not None]
        spread[k] = float(np.std(vals)) if len(vals) > 1 else 0.0
    lines = [
        "| run | status | full F(s≥0.06) | full mean F | full low-s F | full worst quad | full p90 err | ideal mean F | noise mean F | noise high-corr F | proxy | proxy_norm |",
        "|" + "---|" * 12,
    ]
    ref = {exp: ref_row(exp) for exp in CFG}
    lines.append(
        f"| stored reference (scores_test.json) | ok | {fmt(ref['synthetic_full_parameter_uncertainty']['fidelity_s_ge_006'])} | "
        f"{fmt(ref['synthetic_full_parameter_uncertainty']['mean_fidelity'])} | {fmt(ref['synthetic_full_parameter_uncertainty']['low_s_fidelity'])} | "
        f"{fmt(ref['synthetic_full_parameter_uncertainty']['worst_nuisance_quadrant_fidelity'])} | {fmt(ref['synthetic_full_parameter_uncertainty']['p90_abs_error'])} | "
        f"{fmt(ref['synthetic_ideal_source']['mean_fidelity'])} | {fmt(ref['synthetic_noise_robustness']['mean_fidelity'])} | "
        f"{fmt(ref['synthetic_noise_robustness']['high_corruption_fidelity'])} | +0.0000 | +0.00 |"
    )
    base = STORED["synthetic_full_parameter_uncertainty"]["results"].get("direct_centroid")
    summary = {}
    for name, r in runs.items():
        imp = improvements(r["rows"])
        p, pn = proxy(imp), proxy(imp, spread)
        rows = r["rows"]
        f, i, n = rows["synthetic_full_parameter_uncertainty"], rows["synthetic_ideal_source"], rows["synthetic_noise_robustness"]
        st = "ok" if str(r["status"]).startswith("ok") else str(r["status"])[:60]
        lines.append(
            f"| {name} | {st} | {fmt(f.get('fidelity_s_ge_006'))} | {fmt(f.get('mean_fidelity'))} | {fmt(f.get('low_s_fidelity'))} | "
            f"{fmt(f.get('worst_nuisance_quadrant_fidelity'))} | {fmt(f.get('p90_abs_error'))} | {fmt(i.get('mean_fidelity'))} | "
            f"{fmt(n.get('mean_fidelity'))} | {fmt(n.get('high_corruption_fidelity'))} | {p:+.4f} | {pn:+.2f} |"
        )
        summary[name] = {"status": r["status"], "proxy": p, "proxy_norm": pn, "rows": rows, "train_rows": r["train"]}

    # seed groups
    groups: dict[str, list[str]] = {}
    for name in runs:
        stem = name.rsplit("_seed", 1)[0] if "_seed" in name else name
        groups.setdefault(stem, []).append(name)
    glines = ["| variant | seeds | proxy mean ± std | full F(s≥0.06) mean | ideal mean F mean | noise mean F mean |", "|---|---|---|---|---|---|"]
    for stem, names in sorted(groups.items()):
        if len(names) < 2:
            continue
        ps = [summary[n]["proxy"] for n in names]
        def m(exp: str, met: str) -> float:
            vals = [summary[n]["rows"][exp].get(met) for n in names]
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else float("nan")
        glines.append(
            f"| {stem} | {len(names)} | {np.mean(ps):+.4f} ± {np.std(ps, ddof=1):.4f} | {m('synthetic_full_parameter_uncertainty', 'fidelity_s_ge_006'):.4f} | "
            f"{m('synthetic_ideal_source', 'mean_fidelity'):.4f} | {m('synthetic_noise_robustness', 'mean_fidelity'):.4f} |"
        )

    # paired comparisons against the same-seed reference
    plines = ["| comparison | Δ full F(s≥0.06) ± SE | Δ ideal mean F ± SE | Δ noise F(s≥0.06) ± SE |", "|---|---|---|---|"]
    labels_path = GYM / "eval" / "test" / "test_labels.npz"
    if labels_path.is_file():
        with np.load(labels_path) as d:
            labels = {k: d[k] for k in d.files}
        pairs = []
        for name in runs:
            if "_seed" in name and not name.startswith("ref_seed"):
                seed = name.rsplit("_seed", 1)[1]
                pairs.append((name, f"ref_seed{seed}"))
        for other in ("ref_seed8", "ref_seed9"):
            pairs.append((other, "ref_seed7"))
        for name in ("better_ensemble3", "bruteforce_mle", "shortcut_symmetry_route", "shortcut_calibrated_moment",
                     "shortcut_constant_prior", "shortcut_baseline_copy"):
            pairs.append((name, "ref_seed7"))
        for a, b in pairs:
            res = paired(labels, a, b)
            if res is None:
                continue
            plines.append(
                f"| {a} − {b} | {res['full'][0]:+.4f} ± {res['full'][1]:.4f} | {res['ideal'][0]:+.4f} ± {res['ideal'][1]:.4f} | "
                f"{res['noise'][0]:+.4f} ± {res['noise'][1]:.4f} |"
            )
            summary.setdefault("_paired", {})[f"{a} - {b}"] = res

    text = "\n".join(
        ["# Hardening checks: hidden-test scores", "", "Proxy = Σ weight·|coef|·improvement vs the stored reference (unnormalized); "
         "proxy_norm divides each improvement by the metric's std across the valid runs below.", ""]
        + lines + ["", "## Seed groups", ""] + glines + ["", "## Paired per-image comparisons (hidden test)", ""] + plines
        + ["", f"Direct-imaging baseline row (stored): full F(s≥0.06) = {fmt((base or {}).get('fidelity_s_ge_006'))}"]
    )
    (RESULTS / "rank_table.md").write_text(text + "\n")
    (RESULTS / "rank_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    print(text)


if __name__ == "__main__":
    main()
