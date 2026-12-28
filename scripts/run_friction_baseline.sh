#!/usr/bin/env bash
# Friction / soft-pad baseline on the v2 benchmark: 300 trials, seed 13, yaw noise 10 deg,
# aiming error 0 to 25 mm, cylinder and box. Same settings as the dose-response curve (media/charts/curve_data.txt).
cd "$(dirname "$0")/../engine"
OUT=../runs_local/friction_baseline; mkdir -p $OUT
for SH in cyl box; do for V in fric_stock_mu10 fric_stock_mu15_c4 fric_stock_mu20_c6 fric_stock_soft_mu15_c4 fric_wg2_mu15_c4; do
  for E in 0 5 10 15 20 25; do
    R=$(./grasp_bench_v2.exe ../sim_exports/lab_v1/variant_${V}_${SH}.xml 300 13 $OUT/${V}_${SH}_e${E}.csv $E 10 2>/dev/null | tail -1)
    echo "$E $V $SH $R" >> $OUT/results.txt
  done
done; done
echo "ALL DONE" >> $OUT/results.txt
