#!/bin/bash
# TEMPORARY (redteam iteration): run redteam checks; restored with git at the end.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash redteam/run_all.sh \
  ref_seed10 ref_seed11 \
  weaker_less_training_seed8 weaker_less_training_seed9 \
  weaker_coupled_ratio_seed8 weaker_coupled_ratio_seed9 \
  better_fidelity_loss_seed8 better_fidelity_loss_seed9 \
  better_long_fidelity_seed8 better_long_fidelity_seed9 \
  diag_bruteforce_pixel_noise
