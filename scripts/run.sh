#!/bin/bash
# Score every available prediction artifact on the visible train split and the
# held-out test split. This job performs post-hoc evaluation only.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
