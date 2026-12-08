"""Test 03: local MuJoCo grasp-hold test on the exported SO-101 scene (free, no cloud).

Places a 20 g object between the open jaws, closes the gripper, then swings the
arm and measures how far the object slips relative to the gripper.
Variants compare the stock finger-pad contact model with grippier pads.
"""
import sys
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
XML = ROOT / "sim_exports" / "lab_v1" / "mujoco_scene.xml"


def find(model, kind, suffix):
    for i in range(getattr(model, "n" + kind)):
        name = mujoco.mj_id2name(model, getattr(mujoco, "mjtObj").__dict__["mjOBJ_" + kind.upper()], i) or ""
        if name.endswith(suffix):
            return i
    raise KeyError(suffix)


def run(shape="cylinder", friction=0.6, condim=3, pad_scale=1.0, settle=1.0, verbose=False):
    spec = mujoco.MjSpec.from_file(str(XML))
    # optional pad tuning, standing in for a custom finger design
    for g in spec.geoms:
        if g.name.endswith("finger_pad"):
            g.friction = [friction, 0.005, 0.0001]
            g.condim = condim
    obj = spec.worldbody.add_body(name="obj", pos=[0, 0, 0.5])
    obj.add_freejoint()
    if shape == "cylinder":
        obj.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.02, 0], mass=0.02,
                     friction=[friction, 0.005, 0.0001], condim=condim)
    else:
        obj.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.015, 0.015], mass=0.02,
                     friction=[friction, 0.005, 0.0001], condim=condim)
    m = spec.compile()
    d = mujoco.MjData(m)

    jaw_act = find(m, "actuator", "___6")
    sh_act = find(m, "actuator", "___2")
    fixed_pad = find(m, "geom", "fixed_finger_pad")
    moving_pad = find(m, "geom", "moving_finger_pad")
    grip_body = m.geom_bodyid[fixed_pad]
    obj_body = find(m, "body", "obj")
    obj_q = m.jnt_qposadr[m.body_jntadr[obj_body]]

    # open the jaw and hold the arm still with gravity off while placing the object
    m.opt.gravity[:] = 0
    d.ctrl[jaw_act] = 1.2
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    mid = 0.5 * (d.geom_xpos[fixed_pad] + d.geom_xpos[moving_pad])
    d.qpos[obj_q:obj_q + 3] = mid
    d.qpos[obj_q + 3:obj_q + 7] = [1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    # close the jaw
    d.ctrl[jaw_act] = m.actuator_ctrlrange[jaw_act][0]
    for _ in range(int(settle / m.opt.timestep)):
        mujoco.mj_step(m, d)

    def rel():
        R = d.xmat[grip_body].reshape(3, 3)
        return R.T @ (d.xpos[obj_body] - d.xpos[grip_body])

    r0 = rel()
    # gravity on, then swing the shoulder
    m.opt.gravity[:] = [0, 0, -9.81]
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    for t in np.linspace(0, 1, int(1.5 / m.opt.timestep)):
        d.ctrl[sh_act] = -0.8 * t
        mujoco.mj_step(m, d)
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    slip_mm = float(np.linalg.norm(rel() - r0) * 1000)
    jaw_angle = float(d.qpos[m.jnt_qposadr[m.actuator_trnid[jaw_act][0]]])
    return slip_mm, jaw_angle


if __name__ == "__main__":
    print(f"mujoco {mujoco.__version__}")
    rows = []
    for shape in ["cylinder", "box"]:
        for label, fr, cd in [("stock pads (mu 0.6, condim 3)", 0.6, 3),
                              ("grippy pads (mu 1.2, condim 4)", 1.2, 4),
                              ("grippy + torsional (mu 1.2, condim 6)", 1.2, 6)]:
            slip, jaw = run(shape, fr, cd)
            held = "HELD" if slip < 10 else "DROPPED/SLIPPED"
            rows.append(f"{shape:8s} | {label:38s} | slip {slip:8.1f} mm | jaw {jaw:+.3f} rad | {held}")
    print("\n".join(rows))
