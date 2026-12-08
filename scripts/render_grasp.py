"""Render one grasp trial (before close, mid close, after close) to PNGs to sanity-check the benchmark."""
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
xml = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sim_exports/lab_v1/variant_stock_cyl.xml"
depth = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03
out = ROOT / "renders"
out.mkdir(exist_ok=True)

m = mujoco.MjModel.from_xml_path(str(xml))
d = mujoco.MjData(m)
gid = lambda suf: [g for g in range(m.ngeom) if (m.geom(g).name or "").endswith(suf)][0]
aid = lambda suf: [i for i in range(m.nu) if m.actuator(i).name.endswith(suf)][0]
fp, mp, og = gid("fixed_finger_pad"), gid("moving_finger_pad"), gid("obj_geom")
jaw = aid("___6")
grip_body = m.geom_bodyid[fp]
oq = m.jnt_qposadr[m.body_jntadr[m.body("obj").id]]

m.opt.gravity[:] = 0
d.ctrl[jaw] = 1.2
for _ in range(400):
    mujoco.mj_step(m, d)
ft = np.zeros(6)
mujoco.mj_geomDistance(m, d, fp, mp, 0.3, ft)
u = ft[3:] - ft[:3]; u /= np.linalg.norm(u)
c0 = 0.5 * (ft[:3] + ft[3:])
v = d.geom_xmat[fp].reshape(3, 3)[:, 2].copy(); v -= u * (v @ u); v /= np.linalg.norm(v)
if v @ (c0 - d.xpos[grip_body]) < 0:
    v = -v
d.qpos[oq:oq + 3] = c0 + depth * v
d.qpos[oq + 3:oq + 7] = [1, 0, 0, 0]
mujoco.mj_forward(m, d)

m.vis.headlight.ambient[:] = [0.6, 0.6, 0.6]
m.vis.headlight.diffuse[:] = [0.6, 0.6, 0.6]
m.geom_rgba[og] = [0.9, 0.2, 0.1, 1]
m.geom_rgba[fp] = [0.1, 0.6, 0.9, 0.8]
m.geom_rgba[mp] = [0.1, 0.9, 0.3, 0.8]
for g in range(m.ngeom):  # V-groove halves
    n = m.geom(g).name or ""
    if n.endswith("_va") or n.endswith("_vb") or n.startswith("wg1_"):
        m.geom_rgba[g] = [0.95, 0.75, 0.1, 0.9]
    if g in (fp, mp) and m.geom_contype[g] == 0:
        m.geom_rgba[g] = [0, 0, 0, 0]  # hide the non-colliding marker
r = mujoco.Renderer(m, 480, 640)
cam = mujoco.MjvCamera()
cam.lookat[:] = c0
cam.distance = 0.25
import os
cam.azimuth, cam.elevation = float(os.environ.get("AZ", 0)), float(os.environ.get("EL", -30))
opt = mujoco.MjvOption()
opt.geomgroup[3] = 1  # show collision geoms (pads)
opt.geomgroup[2] = 0  # hide visual meshes so pads are clear
frames = []
def snap(tag):
    r.update_scene(d, cam, opt)
    img = r.render()
    Image.fromarray(img).save(out / f"grasp_{xml.stem}_{tag}.png")
    frames.append(img)
snap("0_open")
d.ctrl[jaw] = m.actuator_ctrlrange[jaw][0]
for i in range(400):
    mujoco.mj_step(m, d)
    if i == 60:
        snap("1_mid")
snap("2_closed")
print("object moved", np.linalg.norm(d.qpos[oq:oq + 3] - (c0 + depth * v)) * 1000, "mm; ncon", d.ncon)
Image.fromarray(np.hstack(frames)).save(out / f"grasp_{xml.stem}_strip.png")
print(out / f"grasp_{xml.stem}_strip.png")
