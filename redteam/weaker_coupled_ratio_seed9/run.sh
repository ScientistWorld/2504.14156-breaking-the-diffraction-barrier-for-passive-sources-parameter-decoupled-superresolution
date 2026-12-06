#!/bin/bash
# Weaker variant (key idea removed): the CNN is supervised on the odd/even HG ratio p1/p0 of Eq. 5, which depends on coherence, balance and phase, and inverted with the ideal-source relation, instead of the same-parity ratio the paper uses to decouple those parameters. Same data, CNN, loss and budget as the reference, seed 9.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
WORK="$(make_scratch "$(basename "$HERE")")"
reuse_baseline_artifact "$WORK"
# Put the variant in place as an agent editing method/ would.
cp "$RT_ROOT/_lib/train_variant.py" "$WORK/method/train_variant.py"
(cd "$WORK" && python -m method.train_variant --seed 9 --target coupled \
  --checkpoint checkpoints/physics_cnn.pt \
  --predictions checkpoints/physics_cnn_predictions.npz) > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
