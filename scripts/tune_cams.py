"""Render the demo cameras at the grasp pose for quick tuning: python tune_cams.py <variant> back side look"""
import sys, subprocess
from pathlib import Path
import numpy as np, mujoco, imageio.v2 as imageio
sys.path.insert(0, str(Path(__file__).parent))
import gen_demos as g
v = sys.argv[1]; w = {"back": float(sys.argv[2]), "side": float(sys.argv[3]), "look": float(sys.argv[4])}
scene = g.build_scene(v, w)
m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
acts = [next(i for i in range(m.nu) if m.actuator(i).name.endswith(f"___{k}")) for k in range(1, 7)]
qadr = [m.jnt_qposadr[m.actuator_trnid[a][0]] for a in acts]
oq = m.jnt_qposadr[m.body_jntadr[m.body("obj").id]]
d.qpos[oq:oq + 7] = [0.0, -0.2, 0.0205, 1, 0, 0, 0]
p = g.plan(scene, 0.0, -0.2, 0.05); p = g.plan(scene, 0.0, -0.2, max(0.024, p["tip"] + 0.004))
r = mujoco.Renderer(m, 224, 224); imgs = []
for key in ("pre", "grasp"):
    for i, qq in enumerate(p[key] + [p["open"]]): d.qpos[qadr[i]] = qq
    mujoco.mj_forward(m, d)
    for cam in ("front", "wrist"):
        r.update_scene(d, camera=cam); imgs.append(r.render())
out = g.ROOT / "renders" / f"cams_{v}.png"; imageio.imwrite(out, np.hstack(imgs)); print(out)
