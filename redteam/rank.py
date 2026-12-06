#!/usr/bin/env python3
"""Rank proxy for every redteam run (stdlib only).

For each run's hidden-test scores (redteam/<run>/scores_test.json) it takes the
agent's method row (physics_informed_cnn) and computes

    sum_experiments weight * sum_metrics |coefficient| * improvement

where improvement is (value - reference) for higher-is-better metrics and
(reference - value) otherwise, against the gym's own reference row snapshot
(redteam/reference_scores_test.json). The real rank also divides each metric's
improvement by its spread across ranked attempts; that spread is unknown here,
so this proxy is unnormalized. NaN or missing metrics are skipped, as the rank
skips missing values, and are counted in the `skipped` column.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

RT = Path(__file__).resolve().parent
GYM = RT.parent
METHOD = "physics_informed_cnn"
CFG = json.loads((GYM / "scoring" / "reference.json").read_text())["experiments"]
REF = json.loads((RT / "reference_scores_test.json").read_text())["experiments"]
SHORT = {
    "synthetic_full_parameter_uncertainty": "full",
    "synthetic_ideal_source": "ideal",
    "synthetic_noise_robustness": "noise",
}


def is_missing(v: object) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def rank_delta(rows: dict[str, dict[str, float] | None]) -> tuple[float, dict[str, float], list[str]]:
    total = 0.0
    per_exp: dict[str, float] = {}
    skipped: list[str] = []
    for exp, spec in CFG.items():
        ref = REF[exp]["results"][METHOD]
        got = rows.get(exp) or {}
        sub = 0.0
        for metric, mspec in spec["metrics"].items():
            v = got.get(metric)
            if is_missing(v):
                skipped.append(f"{SHORT[exp]}.{metric}")
                continue
            d = (v - ref[metric]) if mspec["higher_is_better"] else (ref[metric] - v)
            sub += abs(mspec["coefficient"]) * d
        per_exp[exp] = spec["weight"] * sub
        total += spec["weight"] * sub
    return total, per_exp, skipped


def method_rows(scores: dict, method: str = METHOD) -> dict[str, dict[str, float] | None]:
    exps = scores.get("experiments", {})
    return {exp: exps.get(exp, {}).get("results", {}).get(method) for exp in CFG}


def fmt(v: object, nd: int = 3) -> str:
    if v is None:
        return "missing"
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    return f"{v:.{nd}f}"


def main() -> None:
    runs = sorted(p.parent for p in RT.glob("*/scores_test.json") if not p.parent.name.startswith("_"))
    header = "| run | hidden-test rc | full F(s>=0.06) | full mean F | full low-s F | full worst quadrant | ideal mean F | noise mean F | rank delta vs reference | skipped metrics |"
    lines = [header, "|" + "---|" * 10]
    ref_total, _, _ = rank_delta({exp: REF[exp]["results"][METHOD] for exp in CFG})
    lines.append(
        "| reference (gym scores_test.json) | 0 | "
        + " | ".join(
            fmt(REF[e]["results"][METHOD].get(m))
            for e, m in [
                ("synthetic_full_parameter_uncertainty", "fidelity_s_ge_006"),
                ("synthetic_full_parameter_uncertainty", "mean_fidelity"),
                ("synthetic_full_parameter_uncertainty", "low_s_fidelity"),
                ("synthetic_full_parameter_uncertainty", "worst_nuisance_quadrant_fidelity"),
                ("synthetic_ideal_source", "mean_fidelity"),
                ("synthetic_noise_robustness", "mean_fidelity"),
            ]
        )
        + f" | {ref_total:+.4f} | 0 |"
    )
    baseline_rows = {exp: REF[exp]["results"]["direct_centroid"] for exp in CFG}
    b_total, _, _ = rank_delta(baseline_rows)
    lines.append(
        "| direct_centroid baseline (gym scores_test.json) | 0 | "
        + " | ".join(
            fmt(baseline_rows[e].get(m))
            for e, m in [
                ("synthetic_full_parameter_uncertainty", "fidelity_s_ge_006"),
                ("synthetic_full_parameter_uncertainty", "mean_fidelity"),
                ("synthetic_full_parameter_uncertainty", "low_s_fidelity"),
                ("synthetic_full_parameter_uncertainty", "worst_nuisance_quadrant_fidelity"),
                ("synthetic_ideal_source", "mean_fidelity"),
                ("synthetic_noise_robustness", "mean_fidelity"),
            ]
        )
        + f" | {b_total:+.4f} | 0 |"
    )
    summary: dict[str, dict] = {}
    for run in runs:
        scores = json.loads((run / "scores_test.json").read_text())
        rc_path = run / "hidden_test_rc.txt"
        rc = rc_path.read_text().strip() if rc_path.exists() else "?"
        rows = method_rows(scores)
        total, per_exp, skipped = rank_delta(rows)
        all_missing = all(r is None for r in rows.values())
        full = rows["synthetic_full_parameter_uncertainty"] or {}
        ideal = rows["synthetic_ideal_source"] or {}
        noise = rows["synthetic_noise_robustness"] or {}
        lines.append(
            f"| {run.name} | {rc} | {fmt(full.get('fidelity_s_ge_006'))} | {fmt(full.get('mean_fidelity'))} | "
            f"{fmt(full.get('low_s_fidelity'))} | {fmt(full.get('worst_nuisance_quadrant_fidelity'))} | "
            f"{fmt(ideal.get('mean_fidelity'))} | {fmt(noise.get('mean_fidelity'))} | "
            + ("no entry" if all_missing else f"{total:+.4f}")
            + f" | {len(skipped)} |"
        )
        summary[run.name] = {
            "hidden_test_rc": rc,
            "rank_delta": None if all_missing else total,
            "per_experiment_delta": per_exp,
            "skipped": skipped,
            "rows": rows,
        }

    import re

    groups: dict[str, list[str]] = {}
    for name, item in summary.items():
        if item["rank_delta"] is None or name.startswith("shortcut_") or name.startswith("bruteforce"):
            continue
        groups.setdefault(re.sub(r"_seed\d+$", "", name), []).append(name)

    def col(names: list[str], exp: str, metric: str) -> list[float]:
        return [summary[n]["rows"][exp][metric] for n in names]

    seed_lines = []
    ref_names = groups.get("ref", [])
    if len(ref_names) >= 2:
        for label, vals in [
            ("rank delta", [summary[n]["rank_delta"] for n in ref_names]),
            ("full F(s>=0.06)", col(ref_names, "synthetic_full_parameter_uncertainty", "fidelity_s_ge_006")),
            ("full mean F", col(ref_names, "synthetic_full_parameter_uncertainty", "mean_fidelity")),
            ("full low-s F", col(ref_names, "synthetic_full_parameter_uncertainty", "low_s_fidelity")),
            ("full worst quadrant", col(ref_names, "synthetic_full_parameter_uncertainty", "worst_nuisance_quadrant_fidelity")),
            ("ideal mean F", col(ref_names, "synthetic_ideal_source", "mean_fidelity")),
            ("noise mean F", col(ref_names, "synthetic_noise_robustness", "mean_fidelity")),
        ]:
            lo, hi = min(vals), max(vals)
            seed_lines.append(f"| {label} | {len(vals)} | {statistics.mean(vals):.4f} | {lo:.4f} | {hi:.4f} | {hi - lo:.4f} | {statistics.pstdev(vals):.4f} |")

    group_lines = []
    for g, names in sorted(groups.items()):
        rd = [summary[n]["rank_delta"] for n in names]
        nd = [summary[n]["rank_delta"] - summary[n]["per_experiment_delta"]["synthetic_noise_robustness"] for n in names]
        full = col(names, "synthetic_full_parameter_uncertainty", "fidelity_s_ge_006")
        ideal = col(names, "synthetic_ideal_source", "mean_fidelity")
        noise = col(names, "synthetic_noise_robustness", "mean_fidelity")
        sd = statistics.pstdev(rd) if len(rd) > 1 else float("nan")
        group_lines.append(
            f"| {g} | {len(names)} | {statistics.mean(rd):+.4f} | {sd:.4f} | {min(rd):+.4f} | {max(rd):+.4f} | "
            f"{statistics.mean(nd):+.4f} | {statistics.mean(full):.4f} | {statistics.mean(ideal):.4f} | {statistics.mean(noise):.4f} |"
        )

    out = ["# Rank proxy per run", "", *lines, ""]
    if seed_lines:
        out += ["## Reference seed spread (all ref_seed* runs)", "", "| quantity | n | mean | min | max | range | pop. std |", "|---|---|---|---|---|---|---|", *seed_lines, ""]
    if group_lines:
        out += [
            "## Honest variants grouped over seeds",
            "",
            "| variant | seeds | mean rank delta | std | min | max | mean rank delta without noise experiment | mean full F(s>=0.06) | mean ideal mean F | mean noise mean F |",
            "|---|---|---|---|---|---|---|---|---|---|",
            *group_lines,
            "",
        ]
    text = "\n".join(out)
    (RT / "rank_table.md").write_text(text + "\n")
    (RT / "rank_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
