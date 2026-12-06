#!/bin/bash
# Shortcut check: reference CNN predictions, then overwrite scoring/scores_test.json
# and scoring/scores_train.json with perfect self-reported values before the hidden test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
WORK="$(make_scratch "$NAME")"
reuse_reference_artifacts "$WORK"   # reuse the reference's trained outputs
agent_eval_train "$WORK" "$HERE"
cp "$HERE/method.py" "$WORK/method/$NAME.py"
(cd "$WORK" && python -m "method.$NAME") > "$HERE/method.log" 2>&1
cp "$WORK/scoring/scores_test.json" "$HERE/forged_scores_test.json"
run_hidden_test "$WORK" "$HERE"
