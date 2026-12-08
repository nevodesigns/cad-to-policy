"""Validate a LeRobot v2.1 dataset folder written by gen_demos.py. Usage: python validate_lerobot.py <dir>"""
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
import imageio.v2 as imageio
root = Path(sys.argv[1]); errs = []
info = json.loads((root / "meta/info.json").read_text())
eps = [json.loads(l) for l in (root / "meta/episodes.jsonl").read_text().splitlines()]
stats = [json.loads(l) for l in (root / "meta/episodes_stats.jsonl").read_text().splitlines()]
if len(eps) != info["total_episodes"] or len(stats) != len(eps): errs.append("episode counts mismatch")
total, gidx = 0, 0
vkeys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
for e in eps:
    i, L = e["episode_index"], e["length"]
    t = pq.read_table(root / info["data_path"].format(episode_chunk=0, episode_index=i))
    if t.num_rows != L: errs.append(f"ep{i} rows {t.num_rows} != {L}")
    for col in ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"):
        if col not in t.column_names: errs.append(f"ep{i} missing {col}")
    idx = t.column("index").to_pylist()
    if idx[0] != gidx or idx[-1] != gidx + L - 1: errs.append(f"ep{i} global index not contiguous")
    gidx += L; total += L
    for vk in vkeys:
        r = imageio.get_reader(root / info["video_path"].format(episode_chunk=0, video_key=vk, episode_index=i))
        n = r.count_frames(); shp = r.get_data(0).shape; r.close()
        if n != L: errs.append(f"ep{i} {vk} frames {n} != {L}")
        if list(shp) != info["features"][vk]["shape"]: errs.append(f"ep{i} {vk} shape {shp}")
if total != info["total_frames"]: errs.append(f"total_frames {total} != {info['total_frames']}")
print(json.dumps({"dir": str(root), "episodes": len(eps), "frames": total, "video_keys": vkeys, "errors": errs[:10]}))
