#!/bin/bash
# Job script (iteration 11 hardening check).
#  1. build the dev and hidden-test input pools (skipped if already built);
#  2. reproduce the reference end to end (seed 7, nothing else running);
#  3. score every method on the train slice and the hidden test;
#  4. run the hardening checks (variants, brute force, shortcuts) through the hidden test.
# SMOKE=1 shrinks training to a pipeline check.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export SMOKE="${SMOKE:-0}"
if [[ "$SMOKE" == "1" ]]; then export HT_RESULTS="$REPO_ROOT/redteam/hardened/results_smoke"; fi

python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m eval.train.make_inputs
python -m eval.test.make_inputs

rm -f checkpoints/physics_cnn.pt checkpoints/physics_cnn_predictions.npz scoring/scores.json
if [[ "$SMOKE" == "1" ]]; then
  export TRAIN_SAMPLES=3000 VAL_SAMPLES=500 EPOCHS=1
fi
bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py || true

bash redteam/hardened/run_all.sh
