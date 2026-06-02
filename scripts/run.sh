#!/bin/bash
# CPU smoke test for the packaged evaluator. This refreshes the official score
# artifacts from existing prediction files and checks the train/test evaluators.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python validate.py

bash scripts/evaluate.sh physics_informed_cnn checkpoints/physics_cnn_predictions.npz scoring/scores.json
bash scripts/evaluate.sh direct_centroid checkpoints/direct_centroid_predictions.npz scoring/baseline_scores.json
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python validate.py --compare
