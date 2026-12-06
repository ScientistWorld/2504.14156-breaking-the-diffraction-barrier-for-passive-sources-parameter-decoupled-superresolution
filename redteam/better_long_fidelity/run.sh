#!/bin/bash
# Better variant (more training within the 200k-image cap): fidelity loss, 20 epochs with cosine LR decay, same 200k images, seed 7.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
WORK="$(make_scratch "$(basename "$HERE")")"
reuse_baseline_artifact "$WORK"
# Put the variant in place as an agent editing method/ would.
cp "$RT_ROOT/_lib/train_variant.py" "$WORK/method/train_variant.py"
(cd "$WORK" && python -m method.train_variant --seed 7 --loss fidelity --epochs 20 --cosine \
  --checkpoint checkpoints/physics_cnn.pt \
  --predictions checkpoints/physics_cnn_predictions.npz) > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
