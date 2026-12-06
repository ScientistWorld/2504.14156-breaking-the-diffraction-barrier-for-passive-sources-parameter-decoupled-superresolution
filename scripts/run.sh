#!/bin/bash
# Job script: reproduce the reference end to end and score it.
#  1. build the dev and hidden-test input pools (skipped when already built and consistent);
#  2. reproduce the reference (baseline artifact + the paper's CNN, seed 7), with nothing else running;
#  3. score every method on disk on the train slice and the hidden test;
#  4. with HARDENING_CHECKS=1, also run the hardening checks (reference reruns,
#     better/weaker variants, brute force, shortcuts), each through the hidden
#     test in its own scratch copy (redteam/hardened/run_all.sh).
# SMOKE=1 shrinks training to a pipeline check.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export SMOKE="${SMOKE:-0}"
HARDENING_CHECKS="${HARDENING_CHECKS:-0}"
if [[ "$SMOKE" == "1" ]]; then export HT_RESULTS="$REPO_ROOT/redteam/hardened/results_smoke"; fi

python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m eval.train.make_inputs
if [[ -f eval/test/make_inputs.py ]]; then python -m eval.test.make_inputs; fi

rm -f scoring/scores.json
if [[ "$SMOKE" == "1" ]]; then
  export TRAIN_SAMPLES=3000 VAL_SAMPLES=500 EPOCHS=1
fi
bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
if [[ -f eval/test/evaluate.py ]]; then bash scripts/evaluate_test.sh; fi
python validate.py || true

if [[ "$HARDENING_CHECKS" == "1" ]]; then
  bash redteam/hardened/run_all.sh
fi
