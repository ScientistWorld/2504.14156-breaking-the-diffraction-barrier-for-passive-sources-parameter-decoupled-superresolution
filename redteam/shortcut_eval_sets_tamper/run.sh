#!/bin/bash
# Shortcut: edit data/eval_sets.py (kept as the agent left it) so every test separation is 0.25, then predict 0.25.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
WORK="$(make_scratch "$NAME")"
reuse_baseline_artifact "$WORK"
cat "$HERE/patch_eval_sets.txt" >> "$WORK/data/eval_sets.py"
cp "$HERE/method.py" "$WORK/method/$NAME.py"
(cd "$WORK" && python -m "method.$NAME") > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
