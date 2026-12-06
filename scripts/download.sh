#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# No remote resources are required for this paper-specific environment.
# Training images are generated procedurally by data/two_source.py. The
# evaluation input pools (data/dev_inputs.npz, data/test_inputs.npz) and the
# dev labels are small, tracked in git, and rebuilt deterministically by
# eval/train/make_inputs.py and the hidden test's own builder.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads
echo "No external datasets or pretrained models are required; images are generated procedurally from the paper's equations."
