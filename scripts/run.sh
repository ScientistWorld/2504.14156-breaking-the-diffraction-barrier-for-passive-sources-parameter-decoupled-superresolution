#!/bin/bash
# Score every available prediction artifact on the visible train split and the
# held-out test split. This job performs post-hoc evaluation only.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
