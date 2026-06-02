#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh's single-method contract:
#   ./evaluate_train.sh <method_and_run_name> <predictions.npz> [scores_path]
#
# With no method argument, enumerates checkpoints/*_predictions.npz and
# evaluates every discovered method into scoring/scores_train.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

SCORES_PATH="${3:-scoring/scores_train.json}"
MANIFEST_PATH="scoring/eval_train_manifest.json"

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

run_one() {
  local method_name="$1"
  local predictions="$2"
  python -m eval.train.evaluate \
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
  mapfile -t prediction_files < <(find checkpoints -maxdepth 1 -type f -name '*_predictions.npz' | sort)
  if [[ "${#prediction_files[@]}" -eq 0 ]]; then
    printf 'No prediction artifacts found under checkpoints/*_predictions.npz\n' >&2
    exit 1
  fi
  for predictions in "${prediction_files[@]}"; do
    run_one "$(method_name_from_prediction "$predictions")" "$predictions"
  done
fi
