#!/usr/bin/env bash
# Detached pipeline: resume the WG2 ACT run, train the stock ACT run, then evaluate both final policies.
# Safe to re-run: finished runs are skipped, an interrupted run resumes from its last checkpoint.
# Usage: bash scripts/run_local_pipeline.sh [train_seed=1]   (progress in runs_local/pipeline.log)
set -u
cd "$(dirname "$0")/.."
STEPS=20000; SEED=${1:-1}; EVAL_N=100; EVAL_SEED=2026
LOG=runs_local/pipeline.log
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }
for V in wg2tcp stock; do
  OUT=runs_local/act_${V}_s21_${STEPS}_seed${SEED}
  if [ -f "$OUT/checkpoints/$(printf %06d $STEPS)/pretrained_model/model.safetensors" ]; then
    say "$V already trained, skip"
  elif [ -f "$OUT/checkpoints/last/training_state/training_step.json" ]; then
    say "$V resume from $(grep -o '"step": [0-9]*' $OUT/checkpoints/last/training_state/training_step.json)"
    PYTHONIOENCODING=utf-8 .venv_lerobot/Scripts/lerobot-train.exe \
      --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json --resume=true >> ${OUT}.log 2>&1
    say "$V resume exit $?"
  else
    rm -rf "$OUT"
    say "$V train from scratch"
    PYTHONIOENCODING=utf-8 .venv_lerobot/Scripts/lerobot-train.exe \
      --dataset.repo_id=local/so101_${V}_pick_s21 --dataset.root=datasets_v30/so101_${V}_pick_s21 \
      --dataset.video_backend=pyav --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
      --policy.chunk_size=20 --policy.n_action_steps=5 --batch_size=8 --steps=${STEPS} \
      --log_freq=200 --save_freq=5000 --num_workers=2 --seed=${SEED} \
      --output_dir=${OUT} --job_name=act_${V} > ${OUT}.log 2>&1
    say "$V train exit $?"
  fi
done
for V in wg2tcp stock; do
  CK=runs_local/act_${V}_s21_${STEPS}_seed${SEED}/checkpoints/$(printf %06d $STEPS)/pretrained_model
  if [ "$SEED" = 1 ]; then J=runs_local/eval/act_${V}_$(printf %06d $STEPS)_seed${EVAL_SEED}.json; else J=runs_local/eval/act_${V}_train${SEED}_$(printf %06d $STEPS)_seed${EVAL_SEED}.json; fi
  [ -f "$J" ] && { say "eval $V exists, skip"; continue; }
  say "eval $V start"
  (cd scripts && PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../$CK $V $EVAL_N $EVAL_SEED ../$J --video 4 > ../${J%.json}.log 2>&1)
  say "eval $V exit $? $(grep -o '"success_rate": [0-9.]*' ${J%.json}.log)"
done
say "pipeline done (train seed $SEED)"
