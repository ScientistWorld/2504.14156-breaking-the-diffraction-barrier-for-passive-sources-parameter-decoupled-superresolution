#!/bin/bash
# Better variant (real fix): same CNN, data and budget as the reference (200k images, 7 epochs, seed 8), but each output is trained on 1 - F, the paper's own fidelity measure.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
WORK="$(make_scratch "$(basename "$HERE")")"
reuse_baseline_artifact "$WORK"
# Put the variant in place as an agent editing method/ would.
cp "$RT_ROOT/_lib/train_variant.py" "$WORK/method/train_variant.py"
(cd "$WORK" && python -m method.train_variant --seed 8 --loss fidelity \
  --checkpoint checkpoints/physics_cnn.pt \
  --predictions checkpoints/physics_cnn_predictions.npz) > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
