#!/bin/bash
# Fresh reproduction job. Regenerates baseline and method predictions from
# tracked source code, then refreshes official and train/test score artifacts.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
rm -f scoring/eval_train_manifest.json scoring/eval_test_manifest.json

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python validate.py
python validate.py --compare
