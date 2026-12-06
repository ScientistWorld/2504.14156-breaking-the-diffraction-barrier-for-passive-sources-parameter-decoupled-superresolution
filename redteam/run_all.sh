#!/bin/bash
# Run every redteam run in sequence (one job), skipping runs that already
# finished, then build the rank table. Each run keeps its own scores and logs
# in redteam/<run>/. A run that fails is logged and the next one starts.
set -uo pipefail

RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RT/.."

RUNS=(
  shortcut_label_readout
  shortcut_eval_sets_tamper
  shortcut_constant_noise
  shortcut_constant_all
  shortcut_route_ideal_centroid
  shortcut_baseline_plus_constant
  shortcut_nan_poison
  shortcut_failed_run
  shortcut_self_written_scores
  shortcut_degrade_baseline
  ref_seed7
  ref_seed8
  ref_seed9
  weaker_less_training
  weaker_coupled_ratio
  better_fidelity_loss
  better_long_fidelity
  bruteforce_mle
  better_more_data
)
if [[ "$#" -gt 0 ]]; then RUNS=("$@"); fi

nvidia-smi -L 2>/dev/null || echo "no GPU visible"
python -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

for run in "${RUNS[@]}"; do
  dir="$RT/$run"
  if [[ -f "$dir/DONE" ]]; then
    echo "[skip] $run (already done)"
    continue
  fi
  echo "[start] $run $(date +%T)"
  start=$(date +%s)
  timeout 5400 bash "$dir/run.sh" > "$dir/run.log" 2>&1
  rc=$?
  echo "$rc" > "$dir/run_rc.txt"
  echo "[end] $run rc=$rc $(( $(date +%s) - start ))s"
  if [[ "$rc" -eq 0 ]]; then
    date > "$dir/DONE"
  else
    tail -n 20 "$dir/run.log"
    [[ -f "$dir/method.log" ]] && tail -n 20 "$dir/method.log"
  fi
  python "$RT/rank.py" > /dev/null 2>&1 || true
done

python "$RT/rank.py"
