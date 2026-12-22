#!/usr/bin/env bash
# Evidence videos: for every training seed of a finished study, replay the validation-selected best stock and WG2
# policies side by side on chosen TEST placements (seed 2026): up to 3 where only WG2 lifts, 1 where both lift and
# 1 where only stock lifts (when such placements exist), so the clips show the whole picture, not only wins.
# Usage: bash scripts/make_evidence_videos.sh <shape cyl|box> <data_seed> <steps> <out_dir>
set -u
cd "$(dirname "$0")/.."
SHAPE=$1; DSEED=$2; STEPS=$3; OUT=$4; mkdir -p "$OUT"
if [ "$SHAPE" = cyl ]; then TAG=""; else TAG="_${SHAPE}"; fi
for S in 1 2 3 4 5; do
  W=$(ls runs_local/eval_ckpt/act_wg2tcp${TAG}_s${DSEED}_${STEPS}_seed${S}_best_*_test2026.json 2>/dev/null | head -1)
  T=$(ls runs_local/eval_ckpt/act_stock${TAG}_s${DSEED}_${STEPS}_seed${S}_best_*_test2026.json 2>/dev/null | head -1)
  [ -n "$W" ] && [ -n "$T" ] || continue
  V="$OUT/seed${S}_stock_vs_wg2.mp4"; [ -f "$V" ] && continue
  EPS=$(.venv_lerobot/Scripts/python - "$W" "$T" <<'EOF'
import json, sys
w = {e["ep"]: e["success"] for e in json.load(open(sys.argv[1]))["results"]}
s = {e["ep"]: e["success"] for e in json.load(open(sys.argv[2]))["results"]}
wo = [e for e in sorted(w) if w[e] and not s[e]][:3]
both = [e for e in sorted(w) if w[e] and s[e]][:1]
so = [e for e in sorted(w) if s[e] and not w[e]][:1]
print(" ".join(map(str, wo + both + so)))
EOF
)
  CKW=$(basename "$W" | sed -E 's/.*_best_([0-9]+)_test2026.json/\1/'); CKS=$(basename "$T" | sed -E 's/.*_best_([0-9]+)_test2026.json/\1/')
  (cd scripts && OBJ_SHAPE=$SHAPE PYTHONIOENCODING=utf-8 ../.venv_lerobot/Scripts/python policy_side_by_side.py \
     ../runs_local/act_stock${TAG}_s${DSEED}_${STEPS}_seed${S}/checkpoints/$CKS/pretrained_model \
     ../runs_local/act_wg2tcp${TAG}_s${DSEED}_${STEPS}_seed${S}/checkpoints/$CKW/pretrained_model \
     2026 "../$V" $EPS > "../${V%.mp4}.log" 2>&1)
  echo "seed $S: stock ckpt $CKS, WG2 ckpt $CKW, test placements $EPS" >> "$OUT/README.txt"
  grep -E "^ep " "${V%.mp4}.log" >> "$OUT/README.txt"
done
