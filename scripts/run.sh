#!/bin/bash
# Rebuild the packaged reproduction from source and refresh all official score
# artifacts. This script is intended for job submission; quick standalone
# evaluation of existing artifacts should use scripts/evaluate.sh directly.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python validate.py
python validate.py --compare
