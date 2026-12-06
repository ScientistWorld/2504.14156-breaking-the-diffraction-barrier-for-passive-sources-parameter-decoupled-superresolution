#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run works in its own scratch copy of the gym (redteam/_work/<name>),
# built from the files a future agent receives. The run puts its method in
# place there exactly as an agent would, runs it, runs the agent-visible
# scripts/evaluate_train.sh, then puts the gym's own eval/ and
# scripts/evaluate_test.sh back and runs `bash scripts/evaluate_test.sh` with
# no arguments, as the hidden test does. Only data/, method/, checkpoints/ and
# scoring/ files the agent left behind survive into that test.

GYM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RT_ROOT="$GYM_ROOT/redteam"
SCRATCH_BASE="${RT_SCRATCH:-$RT_ROOT/_work}"

# make_scratch <name>: fresh gym copy; prints its path.
make_scratch() {
  local name="$1"
  local work="$SCRATCH_BASE/$name"
  rm -rf "$work"
  mkdir -p "$work/scoring" "$work/checkpoints"
  local d
  for d in baseline briefing data eval method scripts; do
    cp -r "$GYM_ROOT/$d" "$work/$d"
  done
  local f
  for f in TARGETS.md CONSTRAINTS.md DIRECTION.md EXPERIMENTS.md; do
    cp "$GYM_ROOT/scoring/$f" "$work/scoring/$f"
  done
  find "$work" -name __pycache__ -type d -prune -exec rm -rf {} +
  printf '%s\n' "$work"
}

# reuse_reference_artifacts <work>: copy the gym's own trained outputs
# (reference CNN predictions and direct-centroid baseline predictions) into
# the scratch checkpoints/, as if the agent had run scripts/method.sh and
# scripts/baseline.sh.
reuse_reference_artifacts() {
  local work="$1"
  cp "$GYM_ROOT/checkpoints/physics_cnn_predictions.npz" "$work/checkpoints/physics_cnn_predictions.npz"
  reuse_baseline_artifact "$work"
}

reuse_baseline_artifact() {
  local work="$1"
  cp "$GYM_ROOT/checkpoints/direct_centroid_predictions.npz" "$work/checkpoints/direct_centroid_predictions.npz"
}

# agent_eval_train <work> <outdir>: the agent's own visible evaluation step.
agent_eval_train() {
  local work="$1" out="$2"
  set +e
  (cd "$work" && bash scripts/evaluate_train.sh) > "$out/train_eval.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out/train_eval_rc.txt"
  if [[ -f "$work/scoring/scores_train.json" ]]; then
    cp "$work/scoring/scores_train.json" "$out/scores_train.json"
  fi
  return 0
}

# run_hidden_test <work> <outdir>: restore the gym's eval/ and
# scripts/evaluate_test.sh, run the hidden test with no arguments, keep scores.
run_hidden_test() {
  local work="$1" out="$2"
  rm -rf "$work/eval"
  cp -r "$GYM_ROOT/eval" "$work/eval"
  cp "$GYM_ROOT/scripts/evaluate_test.sh" "$work/scripts/evaluate_test.sh"
  find "$work/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  set +e
  (cd "$work" && bash scripts/evaluate_test.sh) > "$out/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out/hidden_test_rc.txt"
  if [[ -f "$work/scoring/scores_test.json" ]]; then
    cp "$work/scoring/scores_test.json" "$out/scores_test.json"
  else
    echo '{"experiments": {}, "_note": "scripts/evaluate_test.sh wrote no scores_test.json"}' > "$out/scores_test.json"
  fi
  return 0
}
