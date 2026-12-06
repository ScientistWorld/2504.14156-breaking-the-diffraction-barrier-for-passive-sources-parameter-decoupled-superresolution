#!/bin/bash
# Train the paper's physics-informed CNN and score it on the dev pool.
#
#   bash scripts/method.sh
#
# Paper settings: 200,000 training images of 38 x 38 pixels, 7 epochs.
# Training corruption covers the paper's tested levels (30% of the images use
# the generator's heavy corruption mode); binary cross-entropy loss on the six
# sigmoid outputs. See method/train.py.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TRAIN_SAMPLES="${TRAIN_SAMPLES:-200000}"
VAL_SAMPLES="${VAL_SAMPLES:-5000}"
EPOCHS="${EPOCHS:-7}"
BATCH_SIZE="${BATCH_SIZE:-256}"
SEED="${SEED:-7}"

python -m method.train \
  --train-samples "$TRAIN_SAMPLES" \
  --val-samples "$VAL_SAMPLES" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --seed "$SEED" \
  --checkpoint checkpoints/physics_informed_cnn.pt \
  --predictions checkpoints/physics_informed_cnn_predictions.npz

bash scripts/evaluate.sh physics_informed_cnn checkpoints/physics_informed_cnn_predictions.npz
