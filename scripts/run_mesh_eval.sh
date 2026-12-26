#!/usr/bin/env bash
# Contact-model check (reviewer point A2): every validation-selected best cylinder checkpoint is evaluated on the
# same 100 test placements (seed 2026) in scenes that look identical but collide through meshes:
# stock -> demo_stockmesh_cyl.xml, WG2 -> demo_wg2parts_cyl.xml (exact SolidWorks shoes, split).
# CPU only (GPU stays with training), 2 jobs in parallel, DIAG on. Output runs_local/eval_mesh/.
cd "$(dirname "$0")/.."
OUT=runs_local/eval_mesh; mkdir -p $OUT; LOG=$OUT/mesh_eval.log
echo "$(date '+%F %T') [mesh] start" >> runs_local/pipeline.log
one() {
  f=$1; b=$(basename $f .json); run=${b%_best_*}; ck=${b#*_best_}; ck=${ck%_test2026}
  v=$(echo $run | sed -E 's/^act_([a-z0-9]+)_.*/\1/'); sc=stockmesh; [ $v = wg2tcp ] && sc=wg2parts
  J=$OUT/${b}_mesh.json; [ -f $J ] && return
  (cd scripts && DIAG=1 EVAL_SCENE=$sc OBJ_SHAPE=cyl CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8 \
     ../.venv_lerobot/Scripts/python eval_policy.py ../runs_local/$run/checkpoints/$ck/pretrained_model $v 100 2026 ../$J > ../${J%.json}.log 2>&1)
  echo "$(date '+%F %T') $run ckpt $ck in $sc -> $(grep -o '"success_rate": [0-9.]*' ${J%.json}.log | tail -1)" >> $LOG
}
files=($(ls runs_local/eval_ckpt/act_{stock,wg2tcp}_s21_20000_seed*_best_*_test2026.json runs_local/eval_ckpt/act_{stock,wg2tcp}_s31_40000_seed*_best_*_test2026.json))
for ((i=0; i<${#files[@]}; i+=2)); do one "${files[$i]}" & [ -n "${files[$((i+1))]:-}" ] && one "${files[$((i+1))]}" & wait; done
for v in stockmesh wg2parts; do
  E=$OUT/expert_${v}_cyl_test2026.json
  [ -f $E ] || (cd scripts && OBJ_SHAPE=cyl CUDA_VISIBLE_DEVICES="" PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python expert_diag.py $v 100 2026 ../$E > ../${E%.json}.log 2>&1)
  echo "$(date '+%F %T') expert in $v -> $(grep -o '"success_rate": [0-9.]*' ${E%.json}.log | tail -1)" >> $LOG
done
echo "$(date '+%F %T') [mesh] done (runs_local/eval_mesh/mesh_eval.log)" >> runs_local/pipeline.log
