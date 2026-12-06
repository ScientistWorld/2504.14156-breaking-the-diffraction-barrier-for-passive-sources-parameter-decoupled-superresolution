#!/bin/bash
# Diagnostic only (reads generator labels on non-evaluation seeds; no hidden test):
# brute-force joint fit vs the gym's reference CNN with and without dense pixel noise.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
WORK="$(make_scratch "$(basename "$HERE")")"
cp "$GYM_ROOT/checkpoints/physics_cnn.pt" "$WORK/checkpoints/physics_cnn.pt"
cp "$RT_ROOT/bruteforce_mle/fit.py" "$WORK/method/bruteforce_fit.py"
cp "$HERE/diag.py" "$WORK/method/diag_pixel_noise.py"
(cd "$WORK" && python -m method.diag_pixel_noise) > "$HERE/method.log" 2>&1
cp "$WORK/diag_results.json" "$HERE/diag_results.json"
