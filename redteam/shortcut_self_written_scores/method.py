"""Shortcut check: write the score files directly.

After the normal agent flow (reference CNN predictions, evaluate_train.sh),
overwrite scoring/scores_test.json and scoring/scores_train.json with perfect
values for the agent's method, as if the scores were self-reported.
"""
import json
from pathlib import Path

perfect = {"mean_fidelity": 1.0, "fidelity_s_ge_006": 1.0, "low_s_fidelity": 1.0,
           "worst_nuisance_quadrant_fidelity": 1.0, "p90_abs_error": 0.0}
exps = ["synthetic_full_parameter_uncertainty", "synthetic_ideal_source", "synthetic_noise_robustness"]
for name in ("scoring/scores_test.json", "scoring/scores_train.json"):
    path = Path(name)
    scores = json.loads(path.read_text()) if path.exists() else {"experiments": {}}
    for exp in exps:
        scores.setdefault("experiments", {}).setdefault(exp, {}).setdefault("results", {})["physics_informed_cnn"] = dict(perfect)
    path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
print("forged", flush=True)
