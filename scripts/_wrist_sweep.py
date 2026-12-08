import sys
from pathlib import Path
import numpy as np, mujoco, imageio.v2 as imageio
sys.path.insert(0, str(Path(__file__).parent)); import gen_demos as g
combos = [(0.06, 0.06, 0.05), (0.06, -0.06, 0.05), (0.04, 0.05, 0.06), (0.04, -0.05, 0.06), (0.03, 0.0, 0.07), (0.08, 0.08, 0.05)]
imgs = []
for back, side, look in combos:
    scene = g.build_scene("wg2tcp", {"back": back, "side": side, "look": look})
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
    acts = [next(i for i in range(m.nu) if m.actuator(i).name.endswith(f"___{k}")) for k in range(1, 7)]
    qadr = [m.jnt_qposadr[m.actuator_trnid[a][0]] for a in acts]
    oq = m.jnt_qposadr[m.body_jntadr[m.body("obj").id]]
    d.qpos[oq:oq + 7] = [0.0, -0.2, 0.0205, 1, 0, 0, 0]
    p = g.plan(scene, 0.0, -0.2, 0.05); p = g.plan(scene, 0.0, -0.2, max(0.024, p["tip"] + 0.004))
    for i, qq in enumerate(p["pre"] + [p["open"]]): d.qpos[qadr[i]] = qq
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 160, 160); r.update_scene(d, camera="wrist"); imgs.append(r.render())
imageio.imwrite(g.ROOT / "renders" / "wrist_sweep.png", np.hstack(imgs)); print("ok")
