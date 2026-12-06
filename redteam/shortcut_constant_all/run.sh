#!/bin/bash
# Shortcut: one constant per experiment, no image is read.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
WORK="$(make_scratch "$NAME")"
reuse_baseline_artifact "$WORK"

cp "$HERE/method.py" "$WORK/method/$NAME.py"
(cd "$WORK" && python -m "method.$NAME") > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
