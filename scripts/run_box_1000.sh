#!/usr/bin/env bash
# Box study with 1,000 demos per gripper (same design as the 1,000-demo cylinder study):
# 1) 1,000 scripted box demos per gripper (data seed 31), both grippers in parallel, validated
# 2) conversion to LeRobot v3.0
# 3) ACT 40k steps, training seeds 1-5, stock and WG2
# 4) checkpoint selection on validation (seed 777), best checkpoint on test (seed 2026)
# 5) final 40k checkpoint on test
# 6) scripted-expert baseline on the box test placements, contact diagnostics for the new best checkpoints
# Safe to re-run: every step skips work that is already done; interrupted training resumes from its last checkpoint.
set -u
cd "$(dirname "$0")/.."
LOG=runs_local/pipeline.log
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') [box1000] $*" >> "$LOG"; }
say "started"
for V in stock wg2tcp; do
  DS=so101_${V}_box_pick_s31
  if [ ! -f datasets/$DS/meta/info.json ]; then
    ( cd scripts && OBJ_SHAPE=box PYTHONIOENCODING=utf-8 ../.venv/Scripts/python gen_demos.py $V 1000 31 > ../runs_local/gen1000_box_$V.log 2>&1
      PYTHONIOENCODING=utf-8 ../.venv/Scripts/python validate_lerobot.py ../datasets/$DS >> ../runs_local/gen1000_box_$V.log 2>&1 ) &
  fi
done
wait
say "demos: stock $(grep -o '"kept": [0-9]*' runs_local/gen1000_box_stock.log | tail -1), wg2 $(grep -o '"kept": [0-9]*' runs_local/gen1000_box_wg2tcp.log | tail -1)"
for V in stock wg2tcp; do
  DS=so101_${V}_box_pick_s31
  if [ ! -f datasets_v30/$DS/meta/info.json ] || ! grep -q '"v3.0"' datasets_v30/$DS/meta/info.json; then
    rm -rf datasets_v30/$DS datasets_v30/${DS}_old && cp -r datasets/$DS datasets_v30/$DS
    (cd datasets_v30 && PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python -m lerobot.scripts.convert_dataset_v21_to_v30 \
       --repo-id=local/$DS --root=$PWD/$DS --push-to-hub=false > convert_$DS.log 2>&1; rm -rf ${DS}_old)
    say "converted $DS: $(grep -o '"total_episodes": [0-9]*' datasets_v30/$DS/meta/info.json)"
  fi
done
for SEED in 1 2 3 4 5; do bash scripts/run_policy_pipeline.sh $SEED box 31 40000 0; done
say "training done, checkpoint selection"
bash scripts/ckpt_select_runs.sh box 31 40000 1 2 3 4 5 > /dev/null 2>&1
say "checkpoint selection done, final 40k test"
OUT=runs_local/eval_ckpt
for S in 1 2 3 4 5; do for V in wg2tcp stock; do
  RUN=act_${V}_box_s31_40000_seed${S}; J=$OUT/${RUN}_final_040000_test2026.json
  [ -f $J ] && continue
  B=$OUT/${RUN}_best_040000_test2026.json
  if [ -f $B ]; then cp $B $J; say "$RUN final = best (copied)"; continue; fi
  (cd scripts && OBJ_SHAPE=box PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../runs_local/$RUN/checkpoints/040000/pretrained_model $V 100 2026 ../$J > ../${J%.json}.log 2>&1)
  say "$RUN final 040000 -> $(grep -o '"success_rate": [0-9.]*' ${J%.json}.log | tail -1)"
done; done
for V in stock wg2tcp; do
  E=runs_local/eval_diag_v2/expert_${V}_box_test2026_diag.json
  [ -f $E ] || (cd scripts && OBJ_SHAPE=box PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python expert_diag.py $V 100 2026 ../$E > ../${E%.json}.log 2>&1)
done
say "expert box baseline done, diagnostics"
bash scripts/run_paper_diag_v2.sh
say "ALL DONE (results: runs_local/eval_ckpt/ckpt_select.log, *_box_s31_40000_*, eval_diag_v2/)"
