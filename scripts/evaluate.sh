#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment and method, e.g.:
#   {"experiments": {"synthetic_full_parameter_uncertainty": {
#      "results": {"method_name": {"fidelity_s_ge_006": 0.82}}
#   }}}
# Experiment, method, and metric names should match scoring/reference.json
# where applicable.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

METHOD_NAME="${1:-physics_informed_cnn}"
PREDICTIONS="${2:-checkpoints/physics_cnn_predictions.npz}"
SCORES_PATH="${3:-scoring/scores.json}"

python -m eval.evaluate --method-name "$METHOD_NAME" --predictions "$PREDICTIONS" --scores "$SCORES_PATH"
