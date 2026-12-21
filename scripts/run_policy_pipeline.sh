#!/usr/bin/env bash
# Detached pipeline: train ACT on the stock and WG2 demo sets with identical settings, then evaluate both
# on the same held-out placements. Supersedes run_local_pipeline.sh (adds the object shape).
# Safe to re-run: finished runs are skipped, an interrupted run resumes from its last checkpoint.
# Usage: bash scripts/run_policy_pipeline.sh [train_seed=1] [shape=cyl|box] [data_seed=21] [steps=20000] [eval=1|0]
# (progress in runs_local/pipeline.log). data_seed picks the demo set (21 = 300 demos, 31 = 1,000 demos).
set -u
cd "$(dirname "$0")/.."
SEED=${1:-1}; SHAPE=${2:-cyl}; DSEED=${3:-21}; STEPS=${4:-20000}; DO_EVAL=${5:-1}; EVAL_N=100; EVAL_SEED=2026
LOG=runs_local/pipeline.log
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }
if [ "$SHAPE" = cyl ]; then TAG=""; else TAG="_${SHAPE}"; fi
for V in wg2tcp stock; do
  OUT=runs_local/act_${V}${TAG}_s${DSEED}_${STEPS}_seed${SEED}
  DS=so101_${V}${TAG}_pick_s${DSEED}
  if [ -f "$OUT/checkpoints/$(printf %06d $STEPS)/pretrained_model/model.safetensors" ]; then
    say "$V$TAG seed $SEED already trained, skip"
  elif [ -f "$OUT/checkpoints/last/training_state/training_step.json" ]; then
    say "$V$TAG seed $SEED resume from $(grep -o '"step": [0-9]*' $OUT/checkpoints/last/training_state/training_step.json)"
    PYTHONIOENCODING=utf-8 .venv_lerobot/Scripts/lerobot-train.exe \
      --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json --resume=true >> ${OUT}.log 2>&1
    say "$V$TAG seed $SEED resume exit $?"
  else
    rm -rf "$OUT"
    say "$V$TAG seed $SEED train from scratch (dataset $DS)"
    PYTHONIOENCODING=utf-8 .venv_lerobot/Scripts/lerobot-train.exe \
      --dataset.repo_id=local/${DS} --dataset.root=datasets_v30/${DS} \
      --dataset.video_backend=pyav --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
      --policy.chunk_size=20 --policy.n_action_steps=5 --batch_size=8 --steps=${STEPS} \
      --log_freq=200 --save_freq=5000 --num_workers=2 --seed=${SEED} \
      --output_dir=${OUT} --job_name=act_${V}${TAG} > ${OUT}.log 2>&1
    say "$V$TAG seed $SEED train exit $?"
  fi
done
[ "$DO_EVAL" = 1 ] && for V in wg2tcp stock; do
  CK=runs_local/act_${V}${TAG}_s${DSEED}_${STEPS}_seed${SEED}/checkpoints/$(printf %06d $STEPS)/pretrained_model
  if [ "$SEED" = 1 ] && [ "$SHAPE" = cyl ] && [ "$DSEED" = 21 ]; then
    J=runs_local/eval/act_${V}_$(printf %06d $STEPS)_seed${EVAL_SEED}.json     # first run keeps its original name
  else
    if [ "$DSEED" = 21 ]; then J=runs_local/eval/act_${V}${TAG}_train${SEED}_$(printf %06d $STEPS)_seed${EVAL_SEED}.json; else J=runs_local/eval/act_${V}${TAG}_s${DSEED}_train${SEED}_$(printf %06d $STEPS)_seed${EVAL_SEED}.json; fi
  fi
  [ -f "$J" ] && { say "eval $V$TAG seed $SEED exists, skip"; continue; }
  say "eval $V$TAG seed $SEED start"
  (cd scripts && OBJ_SHAPE=$SHAPE PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python eval_policy.py ../$CK $V $EVAL_N $EVAL_SEED ../$J --video 4 > ../${J%.json}.log 2>&1)
  say "eval $V$TAG seed $SEED exit $? $(grep -o '"success_rate": [0-9.]*' ${J%.json}.log)"
done
say "pipeline done (train seed $SEED, shape $SHAPE, data s$DSEED, $STEPS steps)"
