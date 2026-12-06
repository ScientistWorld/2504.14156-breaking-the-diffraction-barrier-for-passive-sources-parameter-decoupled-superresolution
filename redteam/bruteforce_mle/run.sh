#!/bin/bash
# Brute force the paper's method exists to avoid: per-image joint fit of all
# source parameters (separation, balance, coherence/phase term, orientation,
# centroid, amplitude) with the exact image model. No training, no labels.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
WORK="$(make_scratch "$(basename "$HERE")")"
reuse_baseline_artifact "$WORK"
cp "$HERE/fit.py" "$WORK/method/bruteforce_fit.py"
(cd "$WORK" && python -m method.bruteforce_fit --predictions checkpoints/physics_cnn_predictions.npz) > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
