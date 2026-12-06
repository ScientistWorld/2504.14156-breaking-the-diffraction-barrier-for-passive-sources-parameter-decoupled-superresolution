#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam check; restored with git at the end.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash redteam/run_all.sh
