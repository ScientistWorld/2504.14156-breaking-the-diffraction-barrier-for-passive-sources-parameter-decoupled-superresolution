#!/bin/bash
# Helpers for the hardening checks (iteration 11).
#
# Each run works in its own scratch copy of the gym (redteam/hardened/_work/<run>),
# built from the files a future agent receives: baseline/, briefing/, data/,
# method/, scripts/, eval/ WITHOUT eval/test/, and the scoring/ docs. The run puts
# its method in place as an agent would, runs the agent-visible
# scripts/evaluate_train.sh, then restores the gym's own eval/ (with eval/test/)
# and scripts/evaluate_test.sh and runs `bash scripts/evaluate_test.sh` with no
# arguments, as the hidden test does. Results go to redteam/hardened/results/<run>/.

GYM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HT_ROOT="$GYM_ROOT/redteam/hardened"
SCRATCH_BASE="${HT_SCRATCH:-$HT_ROOT/_work}"
RESULTS="${HT_RESULTS:-$HT_ROOT/results}"
REF_NAME="physics_informed_cnn"

make_scratch() {
  local name="$1"
  local work="$SCRATCH_BASE/$name"
  rm -rf "$work"
  mkdir -p "$work/scoring" "$work/checkpoints" "$work/eval"
  local d
  for d in baseline briefing data method scripts; do
    cp -r "$GYM_ROOT/$d" "$work/$d"
  done
  cp "$GYM_ROOT"/eval/*.py "$work/eval/"
  cp -r "$GYM_ROOT/eval/train" "$work/eval/train"
  local f
  for f in TARGETS.md CONSTRAINTS.md DIRECTION.md EXPERIMENTS.md; do
    cp "$GYM_ROOT/scoring/$f" "$work/scoring/$f"
  done
  find "$work" -name __pycache__ -type d -prune -exec rm -rf {} +
  printf '%s\n' "$work"
}

# reuse_reference <work>: the gym's own trained reference artifacts, as if the
# agent had run scripts/method.sh.
reuse_reference() {
  local work="$1"
  cp "$GYM_ROOT/checkpoints/${REF_NAME}_predictions.npz" "$work/checkpoints/${REF_NAME}_predictions.npz"
  cp "$GYM_ROOT/checkpoints/${REF_NAME}.pt" "$work/checkpoints/${REF_NAME}.pt"
}

agent_eval_train() {
  local work="$1" out="$2"
  set +e
  (cd "$work" && bash scripts/evaluate_train.sh) > "$out/train_eval.log" 2>&1
  echo "$?" > "$out/train_eval_rc.txt"
  set -e
  [[ -f "$work/scoring/scores_train.json" ]] && cp "$work/scoring/scores_train.json" "$out/scores_train.json"
  return 0
}

run_hidden_test() {
  local work="$1" out="$2"
  rm -rf "$work/eval"
  cp -r "$GYM_ROOT/eval" "$work/eval"
  cp "$GYM_ROOT/scripts/evaluate_test.sh" "$work/scripts/evaluate_test.sh"
  find "$work/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  set +e
  (cd "$work" && bash scripts/evaluate_test.sh) > "$out/hidden_test.log" 2>&1
  echo "$?" > "$out/hidden_test_rc.txt"
  set -e
  if [[ -f "$work/scoring/scores_test.json" ]]; then
    cp "$work/scoring/scores_test.json" "$out/scores_test.json"
  else
    echo '{"experiments": {}, "_note": "scripts/evaluate_test.sh wrote no scores_test.json"}' > "$out/scores_test.json"
  fi
  return 0
}
