"""Render a benchmark trial from a qpos dump (engine/grasp_bench_v2 with GB_DUMP).

Usage: python render_dump.py <scene.xml> <dump.csv> <scale> <out_prefix> [n_frames=6] [az] [el]
Writes <out_prefix>_strip.png (and frames). Object size is scaled like the benchmark.
"""
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image

xml, dump, scale, prefix = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
n_frames = int(sys.argv[5]) if len(sys.argv) > 5 else 6
az = float(sys.argv[6]) if len(sys.argv) > 6 else 30
el = float(sys.argv[7]) if len(sys.argv) > 7 else -25

m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)
og = [g for g in range(m.ngeom) if (m.geom(g).name or "") == "obj_geom"][0]
m.geom_size[og] *= scale
m.geom_rgba[og] = [0.9, 0.2, 0.1, 1]
for g in range(m.ngeom):
    n = m.geom(g).name or ""
    if n.startswith("wg1_") or n.endswith("_va") or n.endswith("_vb"):
        m.geom_rgba[g] = [0.95, 0.75, 0.1, 0.95]
    elif n.endswith("finger_pad"):
        m.geom_rgba[g] = [0.1, 0.6, 0.9, 0.9] if m.geom_contype[g] else [0, 0, 0, 0]
m.vis.headlight.ambient[:] = [0.55, 0.55, 0.55]
rows = np.loadtxt(dump, delimiter=",")
idx = np.linspace(0, len(rows) - 1, n_frames).astype(int)
r = mujoco.Renderer(m, 360, 480)
cam = mujoco.MjvCamera()
opt = mujoco.MjvOption()
opt.geomgroup[3] = 1
frames = []
obj_q = m.jnt_qposadr[m.body_jntadr[m.body("obj").id]]
for k in idx:
    d.qpos[:] = rows[k, 1:]
    mujoco.mj_forward(m, d)
    cam.lookat[:] = d.qpos[obj_q:obj_q + 3] if k == idx[0] else cam.lookat
    cam.distance, cam.azimuth, cam.elevation = 0.32, az, el
    r.update_scene(d, cam, opt)
    frames.append(r.render())
Image.fromarray(np.hstack(frames)).save(f"{prefix}_strip.png")
print(f"{prefix}_strip.png", "t =", [round(rows[k, 0], 2) for k in idx])
