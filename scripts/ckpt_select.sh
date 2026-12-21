#!/usr/bin/env bash
# Plan A: pick the best checkpoint of each cylinder run on VALIDATION placements, then report it on the TEST placements.
# Validation: 50 placements, eval seed 777. Test: the usual 100 placements, eval seed 2026. Never select on the test set.
# Outputs: runs_local/eval_ckpt/<run>_<step>_val777.json, <run>_best_<step>_test2026.json, and ckpt_select.log
set -u
cd "$(dirname "$0")/.."
OUT=runs_local/eval_ckpt; mkdir -p $OUT; LOG=$OUT/ckpt_select.log
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
for SEED in 1 2 3 4 5; do for V in wg2tcp stock; do
  RUN=act_${V}_s21_20000_seed${SEED}
  best=""; bestv=-1
  for STEP in 005000 010000 015000 020000; do
    CK=runs_local/$RUN/checkpoints/$STEP/pretrained_model
    J=$OUT/${RUN}_${STEP}_val777.json
    [ -f "$J" ] || (cd scripts && PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../$CK $V 50 777 ../$J > ../${J%.json}.log 2>&1)
    v=$(python -c "import json;print(round(json.load(open('$J'))['success_rate']*100))")
    say "$RUN $STEP val $v%"
    if [ "$v" -ge "$bestv" ]; then bestv=$v; best=$STEP; fi     # ties go to the later checkpoint
  done
  T=$OUT/${RUN}_best_${best}_test2026.json
  if [ ! -f "$T" ]; then
    if [ "$best" = 020000 ]; then       # final checkpoint already tested on the test set: reuse that result
      if [ "$SEED" = 1 ]; then cp runs_local/eval/act_${V}_020000_seed2026.json "$T"; else cp runs_local/eval/act_${V}_train${SEED}_020000_seed2026.json "$T"; fi
    else
      (cd scripts && PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../runs_local/$RUN/checkpoints/$best/pretrained_model $V 100 2026 ../$T > ../${T%.json}.log 2>&1)
    fi
  fi
  say "$RUN BEST $best (val $bestv%) -> test $(python -c "import json;print(round(json.load(open('$T'))['success_rate']*100))")%"
done; done
say "ckpt_select done"
