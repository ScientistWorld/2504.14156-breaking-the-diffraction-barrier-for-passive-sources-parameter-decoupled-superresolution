#!/bin/bash
# Direct-imaging baseline (second moments of the intensity; no training).
#
#   bash scripts/baseline.sh
#
# Writes checkpoints/direct_centroid_predictions.npz for reference. The
# evaluators score their own stored copy of this baseline as the row
# `direct_centroid` (that name is reserved), so every evaluate_*.sh run
# reports it.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

python -m baseline.direct_centroid --predictions checkpoints/direct_centroid_predictions.npz
