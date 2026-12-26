"""Evaluation scenes that keep what the policy SEES and change only how the fingers COLLIDE.

The trained policies were trained in demo_{stock,wg2tcp}_<shape>.xml, where both grippers collide through
box primitives. For the contact-model check, the same cameras, lights and visible shoes are kept, and the
collision geometry is swapped:
  stock -> demo_stockmesh_<shape>.xml : stock pads as box-shaped meshes (variant_stockmesh)
  WG2   -> demo_wg2parts_<shape>.xml  : exact SolidWorks shoes split into plate + sleeve (variant_wg2parts)
so both grippers go through MuJoCo's mesh contact routine. New collision meshes are put in geom group 3,
which the cameras do not render, and the script checks that the first front and wrist frames are pixel
identical to the training scenes.

Usage (.venv_lerobot): OBJ_SHAPE=cyl python make_mesh_eval_scenes.py
"""
import os
import numpy as np
import mujoco
from gen_demos import build_scene, ROOT, IMG

SHAPE = os.environ.get("OBJ_SHAPE", "cyl")
LAB = ROOT / "sim_exports" / "lab_v1"


def first_frames(path):
    m = mujoco.MjModel.from_xml_path(str(path)); d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, IMG, IMG)
    out = []
    for cam in ("front", "wrist"):
        r.update_scene(d, camera=cam); out.append(r.render().copy())
    return out


for train, src in (("stock", "stockmesh"), ("wg2tcp", "wg2parts")):
    out = build_scene(src)
    spec = mujoco.MjSpec.from_file(str(out))
    for g in spec.geoms:
        if g.name.endswith("_asmesh") or g.name.startswith("wg2_"):
            g.group = 3                       # collision only, not rendered
    out.write_text(spec.to_xml(), encoding="utf-8")
    a, b = first_frames(LAB / f"demo_{train}_{SHAPE}.xml"), first_frames(out)
    diffs = [int(np.abs(x.astype(int) - y.astype(int)).max()) for x, y in zip(a, b)]
    print(f"{out.name}: max pixel difference vs demo_{train}_{SHAPE}.xml (front, wrist) = {diffs}")
