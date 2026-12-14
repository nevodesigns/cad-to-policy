#!/usr/bin/env bash
# Train ACT locally on the stock and WG2 300-episode demo sets (LeRobot v3 copies in datasets_v30/).
# Same settings for both; only the finger geometry in the demos differs.
# Usage: bash scripts/train_act_local.sh [steps=20000] [seed=1]
set -u
cd "$(dirname "$0")/.."
STEPS=${1:-20000}; SEED=${2:-1}
for V in wg2tcp stock; do
  OUT=runs_local/act_${V}_s21_${STEPS}_seed${SEED}
  PYTHONIOENCODING=utf-8 .venv_lerobot/Scripts/lerobot-train.exe \
    --dataset.repo_id=local/so101_${V}_pick_s21 --dataset.root=datasets_v30/so101_${V}_pick_s21 \
    --dataset.video_backend=pyav --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --policy.chunk_size=20 --policy.n_action_steps=5 --batch_size=8 --steps=${STEPS} \
    --log_freq=200 --save_freq=5000 --num_workers=2 --seed=${SEED} \
    --output_dir=${OUT} --job_name=act_${V} > ${OUT}.log 2>&1
  echo "$V done exit $? $(date +%H:%M)"
done
