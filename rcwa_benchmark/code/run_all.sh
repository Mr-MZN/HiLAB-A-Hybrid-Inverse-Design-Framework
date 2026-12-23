#!/bin/bash
# Full repeat on one GPU (about 18 hours). Results in out/, logs in logs/. Finished stages are skipped on a rerun.
export KMP_DUPLICATE_LIB_OK=TRUE
cd "$(dirname "$0")"; mkdir -p logs
run() {
  log=logs/$1.log; mk=$2; sc=$3; shift 3
  if grep -q "$mk" "$log" 2>/dev/null; then echo "skip $1"; return; fi
  echo "$(date '+%F %T') start $1"
  python -X utf8 -u $sc "$@" >> "$log" 2>&1
  tail -n 1 "$log"
}
# TO baseline: 70 runs x 75 iterations, scored at 128 orders
run to_baseline          STAGE5_DONE   to_baseline.py       --runs 70 --iters 75
run to_baseline_score    STAGE8_DONE   to_baseline_score.py
# The same 70 runs continued to 200 iterations (14,000 simulations), checkpoints scored at 128 orders
run to_continue          STAGE13_DONE  to_continue.py       --runs 70 --iters 200
run to_continue_score    STAGE13_SCORED to_continue.py      --score
# HiLAB: library, ViT-VAE, latent search, fine-tune
run 1_library            STAGE1_DONE   stage1_library.py    --runs 14 --iters 75 --seed0 200 --out library
run 1_library_score      STAGE9_DONE   stage1_score.py      --lib library
run 2_vae                STAGE2V2_DONE stage2_vae.py        --lib library --out hilab --seed 2 --aug v3x
run 3_search             STAGE3V2_DONE stage3_search.py     --lib library --out hilab --seed 2
run 3_search_score       STAGE7_DONE   stage3_score.py      --out hilab
run 4_finetune           STAGE10_DONE  stage4_finetune.py   --start hilab --iters 75 --out hilab
# Control: the fine-tune stage applied to TO's best run
run to_control_finetune  STAGE10_DONE  stage4_finetune.py   --start to --iters 75 --out to_control
python report.py --results out
