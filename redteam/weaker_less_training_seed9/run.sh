#!/bin/bash
# Weaker variant (less training): reference method with 20k training images and 2 epochs, seed 9.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
WORK="$(make_scratch "$(basename "$HERE")")"
reuse_baseline_artifact "$WORK"
# Put the variant in place as an agent editing method/ would.
cp "$RT_ROOT/_lib/train_variant.py" "$WORK/method/train_variant.py"
(cd "$WORK" && python -m method.train_variant --seed 9 --train-samples 20000 --val-samples 2000 --epochs 2 \
  --checkpoint checkpoints/physics_cnn.pt \
  --predictions checkpoints/physics_cnn_predictions.npz) > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
