#!/bin/bash
# Score one method's prediction artifact on the dev pool (same rules as the
# train slice) and merge it into scoring/scores.json.
#
#   bash scripts/evaluate.sh <method_name> [predictions.npz] [scores_path]
#
# The artifact must hold `dev_pred_s` (and `test_pred_s` for the hidden test);
# see data/inputs.py. Uses only code in eval/.
# Output: {"experiments": {<experiment>: {"results": {<method>: {<metric>: value}}}}}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p scoring

if [[ "$#" -lt 1 ]]; then
  echo "usage: bash scripts/evaluate.sh <method_name> [predictions.npz] [scores_path]" >&2
  exit 2
fi
NAME="$1"
PREDICTIONS="${2:-checkpoints/${NAME}_predictions.npz}"
SCORES_PATH="${3:-scoring/scores.json}"

python -m eval.evaluate --method-name "$NAME" --predictions "$PREDICTIONS" --scores "$SCORES_PATH"
