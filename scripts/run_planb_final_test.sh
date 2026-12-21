#!/usr/bin/env bash
# Plan B: test-set (seed 2026, 100 placements) score of the FINAL 40k checkpoint of every run, for the
# final-vs-best comparison. Reuses the best-checkpoint test file when the best IS 040000.
set -u
cd "$(dirname "$0")/.."
OUT=runs_local/eval_ckpt; LOG=$OUT/planb_final_test.log
for S in 1 2 3 4 5; do for V in wg2tcp stock; do
  RUN=act_${V}_s31_40000_seed${S}; J=$OUT/${RUN}_final_040000_test2026.json
  [ -f $J ] && continue
  B=$OUT/${RUN}_best_040000_test2026.json
  if [ -f $B ]; then cp $B $J; echo "$(date '+%F %T') $RUN final = best (copied)" >> $LOG; continue; fi
  (cd scripts && OBJ_SHAPE=cyl PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../runs_local/$RUN/checkpoints/040000/pretrained_model $V 100 2026 ../$J > ../${J%.json}.log 2>&1)
  echo "$(date '+%F %T') $RUN final 040000 -> $(grep -o '"success_rate": [0-9.]*' ${J%.json}.log | tail -1)" >> $LOG
done; done
echo "$(date '+%F %T') planb final test done" >> $LOG
