#!/bin/bash
# Reference method exactly as shipped (method/train.py, 200k images, 7 epochs), seed 11.
# Seed-spread check: rerun the reference and score it on the hidden test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
WORK="$(make_scratch "$(basename "$HERE")")"
reuse_baseline_artifact "$WORK"
(cd "$WORK" && python -m method.train --seed 11 \
  --checkpoint checkpoints/physics_cnn.pt \
  --predictions checkpoints/physics_cnn_predictions.npz) > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
