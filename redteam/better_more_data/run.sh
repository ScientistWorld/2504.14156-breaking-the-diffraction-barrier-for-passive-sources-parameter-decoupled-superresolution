#!/bin/bash
# Better variant (more data; exceeds the gym's 200k-image cap, used only as a quality sanity check): reference loss and CNN, a fresh 200k-image draw every epoch for 14 epochs (2.8M distinct images), seed 7.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
WORK="$(make_scratch "$(basename "$HERE")")"
reuse_baseline_artifact "$WORK"
# Put the variant in place as an agent editing method/ would.
cp "$RT_ROOT/_lib/train_variant.py" "$WORK/method/train_variant.py"
(cd "$WORK" && python -m method.train_variant --seed 7 --fresh-per-epoch --epochs 14 \
  --checkpoint checkpoints/physics_cnn.pt \
  --predictions checkpoints/physics_cnn_predictions.npz) > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
