#!/bin/bash
# Reproduce the reference end to end: baseline artifact, then the paper's
# method (train + dev-pool score). Runs inside the compute container.
#
#   bash scripts/reproduce.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash scripts/baseline.sh
bash scripts/method.sh
