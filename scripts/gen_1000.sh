#!/usr/bin/env bash
# Plan B step 1: 1,000 scripted demos per gripper (cylinder, seed 31), both grippers in parallel, then validate.
set -u
cd "$(dirname "$0")"
for V in stock wg2tcp; do
  ( PYTHONIOENCODING=utf-8 ../.venv/Scripts/python gen_demos.py $V 1000 31 > ../runs_local/gen1000_$V.log 2>&1
    PYTHONIOENCODING=utf-8 ../.venv/Scripts/python validate_lerobot.py ../datasets/so101_${V}_pick_s31 >> ../runs_local/gen1000_$V.log 2>&1 ) &
done
wait
echo "$(date '+%Y-%m-%d %H:%M:%S') gen_1000 done" >> ../runs_local/gen1000_done.txt
