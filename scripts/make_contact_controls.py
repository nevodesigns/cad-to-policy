"""Contact-method controls for the geometry cross-check.

MuJoCo uses dedicated routines for primitive shapes (box, cylinder) and a general convex routine for
meshes. These controls keep the geometry identical and only change how contact is computed:
  variant_stockmesh_{cyl,box}.xml   stock SO-101 finger pads (boxes) given to MuJoCo as box-shaped meshes
  variant_wg2boxmesh_{cyl,box}.xml  the WG2 plate/sleeve boxes given to MuJoCo as box-shaped meshes
Each mesh is the 8 corners of the original box; the original box keeps its name (the planner reads the
pad poses for the tool centre point) but no longer collides.

Usage: python scripts/make_contact_controls.py
"""
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "sim_exports" / "lab_v1"
CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def box_as_mesh(spec, body, g, name):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.array(g.quat, float))
    pts = (CORNERS * np.array(g.size)) @ R.reshape(3, 3).T + np.array(g.pos)
    mesh = spec.add_mesh(name=f"{name}_boxmesh")
    mesh.uservert = pts.reshape(-1).tolist()
    body.add_geom(name=f"{name}_asmesh", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_boxmesh",
                  contype=1, conaffinity=1, condim=g.condim, friction=list(g.friction), mass=0)
    g.contype, g.conaffinity, g.group = 0, 0, 3


def build(src_variant, out_variant, select):
    for shape in ("cyl", "box"):
        spec = mujoco.MjSpec.from_file(str(LAB / f"variant_{src_variant}_{shape}.xml"))
        done = []
        for body in spec.bodies:
            for g in list(body.geoms):
                if g.type == mujoco.mjtGeom.mjGEOM_BOX and (g.contype or g.conaffinity) and select(g.name):
                    short = g.name.split("__")[-1]
                    box_as_mesh(spec, body, g, short)
                    done.append(short)
        spec.compile()
        out = LAB / f"variant_{out_variant}_{shape}.xml"
        out.write_text(spec.to_xml(), encoding="utf-8")
        print(out.name, "boxes converted:", done)


if __name__ == "__main__":
    build("stock", "stockmesh", lambda n: n.endswith("finger_pad"))
    build("wg2tcp", "wg2boxmesh", lambda n: n.startswith("wg1_"))
