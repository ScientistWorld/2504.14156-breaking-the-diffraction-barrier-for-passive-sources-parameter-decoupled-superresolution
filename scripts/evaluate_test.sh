#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's single-method contract:
#   ./evaluate_test.sh <method_and_run_name> <predictions.npz> [scores_path]
#
# With no method argument, reads scoring/scores_train.json and scores every
# method entry found there into scoring/scores_test.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

SCORES_PATH="${3:-scoring/scores_test.json}"
TRAIN_SCORES_PATH="scoring/scores_train.json"
TRAIN_MANIFEST_PATH="scoring/eval_train_manifest.json"
MANIFEST_PATH="scoring/eval_test_manifest.json"

method_name_from_prediction() {
  local path="$1"
  local base
  base="$(basename "$path")"
  local method_name="${base%_predictions.npz}"
  if [[ "$method_name" == "physics_cnn" ]]; then
    method_name="physics_informed_cnn"
  fi
  printf '%s\n' "$method_name"
}

find_prediction_for_method() {
  local method_name="$1"
  local candidate
  for candidate in \
    "checkpoints/${method_name}_predictions.npz" \
    "checkpoints/${method_name//-/_}_predictions.npz"
  do
    if [[ -f "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done

  mapfile -t matches < <(find checkpoints -maxdepth 1 -type f -name "*${method_name}*_predictions.npz" | sort)
  if [[ "${#matches[@]}" -eq 1 ]]; then
    printf '%s\n' "${matches[0]}"
    return 0
  fi

  printf 'Could not find exactly one prediction artifact for method %s\n' "$method_name" >&2
  return 1
}

manifest_prediction_for_method() {
  local method_name="$1"
  local manifest_path="$2"
  python - "$method_name" "$manifest_path" <<'PY'
import json
import sys
from pathlib import Path

method_name = sys.argv[1]
manifest_path = Path(sys.argv[2])
if not manifest_path.exists():
    raise SystemExit(1)
manifest = json.loads(manifest_path.read_text())
predictions = manifest.get("methods", {}).get(method_name, {}).get("predictions")
if not predictions:
    raise SystemExit(1)
print(predictions)
PY
}

train_score_methods() {
  python - "$TRAIN_SCORES_PATH" <<'PY'
import json
import sys
from pathlib import Path

score_path = Path(sys.argv[1])
if not score_path.exists():
    raise SystemExit(1)
scores = json.loads(score_path.read_text())
methods = sorted(
    {
        method
        for experiment in scores.get("experiments", {}).values()
        for method in experiment.get("results", {})
    }
)
for method in methods:
    print(method)
PY
}

prediction_for_train_method() {
  local method_name="$1"
  local predictions=""
  if predictions="$(manifest_prediction_for_method "$method_name" "$TRAIN_MANIFEST_PATH" 2>/dev/null)"; then
    if [[ -f "$predictions" ]]; then
      printf '%s\n' "$predictions"
      return 0
    fi
  fi
  find_prediction_for_method "$method_name"
}

run_one() {
  local method_name="$1"
  local predictions="$2"
  python -m eval.test.evaluate \
    --method-name "$method_name" \
    --predictions "$predictions" \
    --scores "$SCORES_PATH" \
    --manifest "$MANIFEST_PATH"
}

if [[ "$#" -gt 0 ]]; then
  METHOD_NAME="$1"
  PREDICTIONS="${2:-}"
  if [[ -z "$PREDICTIONS" ]]; then
    PREDICTIONS="$(find_prediction_for_method "$METHOD_NAME")"
  fi
  run_one "$METHOD_NAME" "$PREDICTIONS"
else
  rm -f "$SCORES_PATH" "$MANIFEST_PATH"
  if [[ -f "$TRAIN_SCORES_PATH" ]]; then
    mapfile -t method_names < <(train_score_methods)
  else
    mapfile -t prediction_files < <(find checkpoints -maxdepth 1 -type f -name '*_predictions.npz' | sort)
    method_names=()
    for predictions in "${prediction_files[@]}"; do
      method_names+=("$(method_name_from_prediction "$predictions")")
    done
  fi

  if [[ "${#method_names[@]}" -eq 0 ]]; then
    printf 'No methods found in %s and no prediction artifacts found under checkpoints/*_predictions.npz\n' "$TRAIN_SCORES_PATH" >&2
    exit 1
  fi

  for method_name in "${method_names[@]}"; do
    run_one "$method_name" "$(prediction_for_train_method "$method_name")"
  done
fi
