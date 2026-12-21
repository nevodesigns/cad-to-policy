#!/usr/bin/env bash
# Best-checkpoint selection for any set of runs (generalises ckpt_select.sh).
# Each checkpoint is scored on 50 VALIDATION placements (eval seed 777); the best (ties -> later) is then
# reported on the 100 TEST placements (eval seed 2026). Never select on the test set.
# Usage: bash scripts/ckpt_select_runs.sh <shape cyl|box> <data_seed> <steps> <train seeds...>
set -u
cd "$(dirname "$0")/.."
SHAPE=$1; DSEED=$2; STEPS=$3; shift 3
if [ "$SHAPE" = cyl ]; then TAG=""; else TAG="_${SHAPE}"; fi
OUT=runs_local/eval_ckpt; mkdir -p $OUT; LOG=$OUT/ckpt_select.log
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
for SEED in "$@"; do for V in wg2tcp stock; do
  RUN=act_${V}${TAG}_s${DSEED}_${STEPS}_seed${SEED}
  [ -d runs_local/$RUN/checkpoints ] || { say "$RUN missing, skip"; continue; }
  best=""; bestv=-1
  for CKD in $(ls runs_local/$RUN/checkpoints | grep -E '^[0-9]+$' | sort); do
    J=$OUT/${RUN}_${CKD}_val777.json
    [ -f "$J" ] || (cd scripts && OBJ_SHAPE=$SHAPE PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../runs_local/$RUN/checkpoints/$CKD/pretrained_model $V 50 777 ../$J > ../${J%.json}.log 2>&1)
    v=$(python -c "import json;print(round(json.load(open('$J'))['success_rate']*100))")
    say "$RUN $CKD val $v%"
    if [ "$v" -ge "$bestv" ]; then bestv=$v; best=$CKD; fi
  done
  T=$OUT/${RUN}_best_${best}_test2026.json
  [ -f "$T" ] || (cd scripts && OBJ_SHAPE=$SHAPE PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../runs_local/$RUN/checkpoints/$best/pretrained_model $V 100 2026 ../$T > ../${T%.json}.log 2>&1)
  say "$RUN BEST $best (val $bestv%) -> test $(python -c "import json;print(round(json.load(open('$T'))['success_rate']*100))")%"
done; done
say "ckpt_select_runs done ($SHAPE s$DSEED $STEPS seeds $*)"
