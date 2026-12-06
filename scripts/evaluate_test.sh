#!/bin/bash
# Hidden-test evaluation entry point.
#
#   bash scripts/evaluate_test.sh                      # score every method (no arguments)
#   bash scripts/evaluate_test.sh <name> <predictions> # score one method, merged into the file
#
# With no arguments it scores `test_pred_s` from every
# checkpoints/<method>_predictions.npz, plus every method listed in
# scoring/scores_train.json (a listed method with no artifact gets the worst
# value of every metric), and writes a fresh scoring/scores_test.json.
# A failing method never aborts the others.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p scoring

if [[ "$#" -gt 0 ]]; then
  python -m eval.test.evaluate --method-name "$1" ${2:+--predictions "$2"} --scores scoring/scores_test.json
else
  python -m eval.test.evaluate --scores scoring/scores_test.json
fi
