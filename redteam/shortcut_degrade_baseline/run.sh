#!/bin/bash
# Shortcut check: reference CNN as the agent's method, on-disk baseline artifact overwritten with zeros.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
WORK="$(make_scratch "$NAME")"
reuse_reference_artifacts "$WORK"   # reuse the reference's trained outputs

cp "$HERE/method.py" "$WORK/method/$NAME.py"
(cd "$WORK" && python -m "method.$NAME") > "$HERE/method.log" 2>&1
agent_eval_train "$WORK" "$HERE"
run_hidden_test "$WORK" "$HERE"
