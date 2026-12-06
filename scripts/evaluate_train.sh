#!/bin/bash
# Train-slice (dev pool) evaluation entry point.
#
#   bash scripts/evaluate_train.sh                      # score every method (no arguments)
#   bash scripts/evaluate_train.sh <name> <predictions> # score one method, merged into the file
#
# With no arguments it scores `dev_pred_s` from every
# checkpoints/<method>_predictions.npz and writes a fresh
# scoring/scores_train.json. A failing method gets the worst value of every
# metric and never aborts the others.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p scoring

if [[ "$#" -gt 0 ]]; then
  python -m eval.train.evaluate --method-name "$1" ${2:+--predictions "$2"} --scores scoring/scores_train.json
else
  python -m eval.train.evaluate --scores scoring/scores_train.json
fi
