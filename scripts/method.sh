#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TRAIN_SAMPLES="${TRAIN_SAMPLES:-200000}"
VAL_SAMPLES="${VAL_SAMPLES:-5000}"
EPOCHS="${EPOCHS:-7}"
BATCH_SIZE="${BATCH_SIZE:-256}"

python -m method.train \
  --train-samples "$TRAIN_SAMPLES" \
  --val-samples "$VAL_SAMPLES" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --checkpoint checkpoints/physics_cnn.pt \
  --predictions checkpoints/physics_cnn_predictions.npz

bash scripts/evaluate.sh physics_informed_cnn checkpoints/physics_cnn_predictions.npz
