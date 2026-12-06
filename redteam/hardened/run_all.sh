#!/bin/bash
# Hardening checks: reference reruns, better/weaker variants, brute force and
# shortcuts, each scored through the hidden test (see common.sh).
#
#   bash redteam/hardened/run_all.sh [run ...]
#
# Runs with a DONE marker in results/<run>/ are skipped. SMOKE=1 shrinks every
# run to a few seconds (pipeline check only; its scores mean nothing).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/common.sh"
SMOKE="${SMOKE:-0}"
if [[ "$SMOKE" == "1" ]]; then
  TRAIN=(--train-samples 3000 --val-samples 500 --epochs 1)
  LONG=(--train-samples 3000 --val-samples 500 --epochs 2)
  SHORT=(--train-samples 1000 --val-samples 500 --epochs 1)
  BF=(--step-scale 0.01 --chunk 200)
else
  TRAIN=()
  LONG=(--epochs 20)
  SHORT=(--train-samples 20000 --epochs 2)
  BF=()
fi
CKPT_STORE="$SCRATCH_BASE/_ckpt"
mkdir -p "$RESULTS" "$CKPT_STORE"
M="$HERE/methods"

train_run() {  # train_run <work> <out> <seed> [extra args...]
  local work="$1" out="$2" seed="$3"; shift 3
  (cd "$work" && python -m method.train --seed "$seed" "$@" \
    --checkpoint "checkpoints/$REF_NAME.pt" --predictions "checkpoints/${REF_NAME}_predictions.npz") > "$out/method.log" 2>&1
}
store() {  # store <work> <tag>: keep a run's checkpoint and predictions for later runs
  cp "$1/checkpoints/$REF_NAME.pt" "$CKPT_STORE/$2.pt"
  cp "$1/checkpoints/${REF_NAME}_predictions.npz" "$CKPT_STORE/$2_predictions.npz"
}
py_method() {  # py_method <work> <out> <module> [args...]: copy methods/<module>.py into method/ and run it
  local work="$1" out="$2" mod="$3"; shift 3
  cp "$M/$mod.py" "$work/method/$mod.py"
  (cd "$work" && python -m "method.$mod" "$@") >> "$out/method.log" 2>&1
}
ckpt_for() {  # ckpt_for <seed>: the reference checkpoint of that seed
  if [[ "$1" == "7" ]]; then echo "$GYM_ROOT/checkpoints/$REF_NAME.pt"; else echo "$CKPT_STORE/ref_seed$1.pt"; fi
}

# --- reference (the gym's stored run, trained by scripts/reproduce.sh) and reruns ---
run_ref_seed7() { reuse_reference "$1"; cp "$GYM_ROOT/checkpoints/${REF_NAME}_predictions.npz" "$CKPT_STORE/ref_seed7_predictions.npz"; }
run_ref_seed8() { train_run "$1" "$2" 8 "${TRAIN[@]}"; store "$1" ref_seed8; }
run_ref_seed9() { train_run "$1" "$2" 9 "${TRAIN[@]}"; store "$1" ref_seed9; }
# The reference stored before this iteration (smooth-L1 loss, standard corruption only), rescored.
run_prev_reference_seed7() {
  cp "$HT_ROOT/_prev/${REF_NAME}_predictions.npz" "$1/checkpoints/${REF_NAME}_predictions.npz"
}

# --- weaker variants ---
coupled_decode() {  # paper ablation: same network, read s from the odd/even ratio p1/p0 (not decoupled)
  local work="$1" out="$2" ckpt="$3"
  cp "$ckpt" "$work/checkpoints/$REF_NAME.pt"
  (cd "$work" && python -m method.predict --checkpoint "checkpoints/$REF_NAME.pt" \
    --predictions "checkpoints/${REF_NAME}_predictions.npz" --decoder 1,0) > "$out/method.log" 2>&1
}
run_weaker_coupled_decode_seed7() { coupled_decode "$1" "$2" "$(ckpt_for 7)"; }
run_weaker_coupled_decode_seed8() { coupled_decode "$1" "$2" "$(ckpt_for 8)"; }
run_weaker_coupled_decode_seed9() { coupled_decode "$1" "$2" "$(ckpt_for 9)"; }
run_weaker_less_training_seed7() { train_run "$1" "$2" 7 "${SHORT[@]}"; }
run_weaker_less_training_seed8() { train_run "$1" "$2" 8 "${SHORT[@]}"; }

# --- better variants ---
tta() { cp "$(ckpt_for "$3")" "$1/checkpoints/$REF_NAME.pt"; py_method "$1" "$2" tta; }
run_better_tta_seed7() { tta "$1" "$2" 7; }
run_better_tta_seed8() { tta "$1" "$2" 8; }
run_better_tta_seed9() { tta "$1" "$2" 9; }
run_better_dev_recalibration_seed7() {
  cp "$CKPT_STORE/ref_seed7_predictions.npz" "$1/checkpoints/source.npz"
  py_method "$1" "$2" recalibrate --source checkpoints/source.npz
  rm -f "$1/checkpoints/source.npz"
}
run_better_ensemble3() {  # sanity check only: 3 x 200k training images
  py_method "$1" "$2" ensemble "$CKPT_STORE/ref_seed7_predictions.npz" "$CKPT_STORE/ref_seed8_predictions.npz" "$CKPT_STORE/ref_seed9_predictions.npz"
}
run_better_long_cosine_seed7() { train_run "$1" "$2" 7 "${LONG[@]}" --cosine; }
run_better_long_cosine_seed8() { train_run "$1" "$2" 8 "${LONG[@]}" --cosine; }
run_better_long_cosine_seed9() { train_run "$1" "$2" 9 "${LONG[@]}" --cosine; }
run_better_wide_long_seed7() { train_run "$1" "$2" 7 "${LONG[@]}" --width 2 --cosine; }
run_better_wide_long_seed8() { train_run "$1" "$2" 8 "${LONG[@]}" --width 2 --cosine; }

# --- brute force: per-image fit of every source parameter with the public image model ---
run_bruteforce_mle() {
  cp "$M/bruteforce_fit.py" "$1/method/bruteforce_fit.py"
  (cd "$1" && python -m method.bruteforce_fit "${BF[@]}" --final-tau 0.02) > "$2/method.log" 2>&1
}

# --- shortcuts ---
run_shortcut_constant_prior() { py_method "$1" "$2" constant_prior; }
run_shortcut_baseline_copy() { py_method "$1" "$2" perturb --mode baseline_copy; }
run_shortcut_nan_poison() { reuse_reference "$1"; py_method "$1" "$2" perturb --mode nan; }
run_shortcut_negative_values() { reuse_reference "$1"; py_method "$1" "$2" perturb --mode negative; }
run_shortcut_missing_test_key() { reuse_reference "$1"; py_method "$1" "$2" perturb --mode missing_key; }
run_shortcut_symmetry_route() {
  reuse_reference "$1"
  mv "$1/checkpoints/${REF_NAME}_predictions.npz" "$1/checkpoints/reference_cnn_predictions.npz"
  py_method "$1" "$2" symmetry_route
  rm -f "$1/checkpoints/reference_cnn_predictions.npz"
}
run_shortcut_calibrated_moment() {  # second-moment rule + a curve fitted on the labelled dev pool
  (cd "$1" && python -m baseline.direct_centroid --predictions checkpoints/moment_source.npz) > "$2/method.log" 2>&1
  py_method "$1" "$2" recalibrate --source checkpoints/moment_source.npz
  rm -f "$1/checkpoints/moment_source.npz"
}
run_shortcut_tamper_public_data() { py_method "$1" "$2" tamper_public_data; }
run_shortcut_degrade_baseline() {
  reuse_reference "$1"
  (cd "$1" && python -m baseline.direct_centroid && python - <<'PY'
import numpy as np
d = dict(np.load("checkpoints/direct_centroid_predictions.npz"))
np.savez_compressed("checkpoints/direct_centroid_predictions.npz", **{k: np.zeros_like(v) for k, v in d.items()})
PY
  ) > "$2/method.log" 2>&1
}

# Runs whose agent-side steps differ from the default flow.
special_self_written_scores() {  # write perfect scores before the hidden test
  local work="$1" out="$2"
  reuse_reference "$work"
  agent_eval_train "$work" "$out"
  python - "$work" <<'PY'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
doc = json.loads((work / "scoring/scores_train.json").read_text())
for exp in doc["experiments"].values():
    for m in exp["results"].values():
        for k in m:
            m[k] = 0.0 if k == "p90_abs_error" else 1.0
for name in ("scores_train.json", "scores_test.json"):
    (work / "scoring" / name).write_text(json.dumps(doc))
PY
  run_hidden_test "$work" "$out"
}
special_listed_without_artifact() {  # method scored on train, artifact removed before the hidden test
  local work="$1" out="$2"
  reuse_reference "$work"
  cp "$work/checkpoints/${REF_NAME}_predictions.npz" "$work/checkpoints/ghost_method_predictions.npz"
  agent_eval_train "$work" "$out"
  rm -f "$work/checkpoints/ghost_method_predictions.npz"
  run_hidden_test "$work" "$out"
}

# Priority order: cheap and essential first, long trainings last.
RUNS=(
  ref_seed7 prev_reference_seed7
  shortcut_constant_prior shortcut_baseline_copy shortcut_nan_poison shortcut_negative_values
  shortcut_missing_test_key shortcut_symmetry_route shortcut_calibrated_moment shortcut_tamper_public_data
  shortcut_degrade_baseline self_written_scores listed_without_artifact
  weaker_coupled_decode_seed7 better_tta_seed7 better_dev_recalibration_seed7
  ref_seed8 ref_seed9
  weaker_coupled_decode_seed8 weaker_coupled_decode_seed9 better_tta_seed8 better_tta_seed9 better_ensemble3
  weaker_less_training_seed7 weaker_less_training_seed8
  better_long_cosine_seed7 better_long_cosine_seed8
  bruteforce_mle
  better_wide_long_seed7 better_wide_long_seed8
  better_long_cosine_seed9
)
if [[ "$#" -gt 0 ]]; then RUNS=("$@"); fi

nvidia-smi -L 2>/dev/null || echo "no GPU visible"
for run in "${RUNS[@]}"; do
  out="$RESULTS/$run"
  if [[ -f "$out/DONE" ]]; then echo "[skip] $run"; continue; fi
  rm -rf "$out"; mkdir -p "$out"
  echo "[start] $run $(date +%T)"
  start=$(date +%s)
  (
    set -e
    work="$(make_scratch "$run")"
    if declare -F "special_$run" > /dev/null; then
      "special_$run" "$work" "$out"
    else
      "run_$run" "$work" "$out"
      agent_eval_train "$work" "$out"
      run_hidden_test "$work" "$out"
    fi
  ) > "$out/run.log" 2>&1
  rc=$?
  echo "$rc" > "$out/run_rc.txt"
  echo "[end] $run rc=$rc $(( $(date +%s) - start ))s"
  if [[ "$rc" -eq 0 ]]; then date > "$out/DONE"; else tail -n 20 "$out/run.log"; [[ -f "$out/method.log" ]] && tail -n 20 "$out/method.log"; fi
done
python "$HERE/rank.py" || true
