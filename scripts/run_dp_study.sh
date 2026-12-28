#!/usr/bin/env bash
# Second policy family (reviewer point A5): Diffusion Policy on the 1,000-demo cylinder sets (data seed 31),
# training seeds 1-3 per gripper, 40k steps, then the same selection protocol as ACT: every 5k checkpoint on 50
# validation placements (seed 777), the best on the 100 test placements (seed 2026), plus the final checkpoint.
# Waits for the 1,000-demo box study to finish (one GPU). Starts with a smoke test (tiny train + 2-episode eval);
# if that fails it stops and logs the error. Safe to re-run: finished work is skipped, runs resume from checkpoints.
set -u
cd "$(dirname "$0")/.."
LOG=runs_local/pipeline.log
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') [dp] $*" >> "$LOG"; }
STEPS=40000; DSEED=31
ARGS="--policy.type=diffusion --policy.device=cuda --policy.push_to_hub=false --policy.n_obs_steps=2 --policy.horizon=16
 --policy.n_action_steps=8 --policy.crop_shape=[208,208] --policy.down_dims=[256,512,1024] --policy.noise_scheduler_type=DDIM
 --policy.num_inference_steps=10 --batch_size=8 --num_workers=2 --log_freq=200 --save_freq=5000"
say "waiting for the 1,000-demo box study to finish"
until grep -q "\[box1000\] ALL DONE (results" $LOG; do sleep 120; done
say "started"
# smoke test
SM=runs_local/dp_smoke
if [ ! -f $SM.ok ]; then
  rm -rf $SM
  PYTHONIOENCODING=utf-8 .venv_lerobot/Scripts/lerobot-train.exe --dataset.repo_id=local/so101_wg2tcp_pick_s31 \
    --dataset.root=datasets_v30/so101_wg2tcp_pick_s31 --dataset.video_backend=pyav $ARGS --steps=20 --save_freq=20 \
    --seed=1 --output_dir=$SM --job_name=dp_smoke > $SM.log 2>&1
  (cd scripts && PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../$SM/checkpoints/000020/pretrained_model wg2tcp 2 2026 ../$SM/eval.json >> ../$SM.log 2>&1)
  if [ -f $SM/eval.json ]; then touch $SM.ok; say "smoke test OK"; else say "SMOKE TEST FAILED, see $SM.log; stopping"; exit 1; fi
fi
for SEED in 1 2 3; do for V in wg2tcp stock; do
  OUT=runs_local/dp_${V}_s${DSEED}_${STEPS}_seed${SEED}; DS=so101_${V}_pick_s${DSEED}
  if [ -f "$OUT/checkpoints/$(printf %06d $STEPS)/pretrained_model/model.safetensors" ]; then say "$V seed $SEED already trained, skip"
  elif [ -f "$OUT/checkpoints/last/training_state/training_step.json" ]; then
    say "$V seed $SEED resume"
    PYTHONIOENCODING=utf-8 .venv_lerobot/Scripts/lerobot-train.exe --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json --resume=true >> ${OUT}.log 2>&1
    say "$V seed $SEED resume exit $?"
  else
    rm -rf "$OUT"; say "$V seed $SEED train from scratch"
    PYTHONIOENCODING=utf-8 .venv_lerobot/Scripts/lerobot-train.exe --dataset.repo_id=local/$DS --dataset.root=datasets_v30/$DS \
      --dataset.video_backend=pyav $ARGS --steps=$STEPS --seed=$SEED --output_dir=$OUT --job_name=dp_$V > ${OUT}.log 2>&1
    say "$V seed $SEED train exit $?"
  fi
done; done
say "training done, checkpoint selection"
EV=runs_local/eval_dp; mkdir -p $EV
for SEED in 1 2 3; do for V in wg2tcp stock; do
  RUN=dp_${V}_s${DSEED}_${STEPS}_seed${SEED}; best=""; bestv=-1
  for CKD in $(ls runs_local/$RUN/checkpoints | grep -E '^[0-9]+$' | sort); do
    J=$EV/${RUN}_${CKD}_val777.json
    [ -f $J ] || (cd scripts && PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../runs_local/$RUN/checkpoints/$CKD/pretrained_model $V 50 777 ../$J > ../${J%.json}.log 2>&1)
    v=$(python -c "import json;print(round(json.load(open('$J'))['success_rate']*100))")
    say "$RUN $CKD val $v%"
    if [ "$v" -ge "$bestv" ]; then bestv=$v; best=$CKD; fi
  done
  for CK in $best 040000; do
    T=$EV/${RUN}_${CK}_test2026.json
    [ -f $T ] || (cd scripts && PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../runs_local/$RUN/checkpoints/$CK/pretrained_model $V 100 2026 ../$T > ../${T%.json}.log 2>&1)
  done
  say "$RUN BEST $best (val $bestv%) -> test $(python -c "import json;print(round(json.load(open('$EV/${RUN}_${best}_test2026.json'))['success_rate']*100))")%, final 40k -> test $(python -c "import json;print(round(json.load(open('$EV/${RUN}_040000_test2026.json'))['success_rate']*100))")%"
done; done
say "ALL DONE (results: $EV, lines [dp] ... BEST)"
