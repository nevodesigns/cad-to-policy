"""WG2 scene variants whose finger-shoe collision shape is the real SolidWorks geometry.

Starts from the WG2 (recalibrated TCP) variants built by make_variants.py, adds the shoe meshes exported
from cad/WG2_jaw_shoe.SLDPRT and cad/WG2_fixed_shoe.SLDPRT (STL, part frame, mm) as collision geoms on
the shoe bodies, and switches off the simplified box geoms. Mass and centre of mass stay the explicit
values from SolidWorks mass properties.

MuJoCo collides with the convex hull of each mesh. The shoe's pocket is filled by the finger, so the
hull matches the outside of the shoe; the 1.5 mm TPU recess on the face is filled, as a fitted pad would be.

Usage: python scripts/make_wg2mesh_variants.py
Writes sim_exports/lab_v1/variant_wg2mesh_{cyl,box,cup}.xml (cup only if variant_wg2tcp_cup.xml exists).
"""
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "sim_exports" / "lab_v1"
CAD = ROOT / "cad"
FRICTION = [0.6, 0.005, 0.0001]   # same as the box plates they replace


def build(shape):
    src = LAB / f"variant_wg2tcp_{shape}.xml"
    if not src.exists():
        return None
    spec = mujoco.MjSpec.from_file(str(src))
    bodies = {b.name: b for b in spec.bodies}
    wrist = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname.startswith("wrist_roll_follower"))
    jawm = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname.startswith("moving_jaw"))
    qM = np.zeros(4); mujoco.mju_mat2Quat(qM, np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float).reshape(9))
    qJ = np.zeros(4); mujoco.mju_mulQuat(qJ, np.array(jawm.quat, float), qM)
    for g in spec.geoms:
        if g.name.startswith("wg1_"):
            g.contype, g.conaffinity, g.group = 0, 0, 3          # simplified boxes off
    for key, stl, pos, quat in [("jaw", "WG2_jaw_shoe_partframe.stl", list(jawm.pos), list(qJ)),
                                ("fixed", "WG2_fixed_shoe_partframe.stl", list(wrist.pos), list(wrist.quat))]:
        spec.add_mesh(name=f"wg2_{key}_mesh", file=str(CAD / stl), scale=[0.001, 0.001, 0.001])
        bodies[f"wg1_{key}_shoe"].add_geom(name=f"wg2_{key}_collision", type=mujoco.mjtGeom.mjGEOM_MESH,
                                           meshname=f"wg2_{key}_mesh", pos=pos, quat=quat, contype=1, conaffinity=1,
                                           condim=3, friction=FRICTION, mass=0, rgba=[0.98, 0.74, 0.08, 1])
    m = spec.compile()
    out = LAB / f"variant_wg2mesh_{shape}.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    shoe_mass = [round(1000 * m.body_mass[m.body(f"wg1_{k}_shoe").id], 1) for k in ("jaw", "fixed")]
    return out, shoe_mass


if __name__ == "__main__":
    for s in ("cyl", "box", "cup"):
        r = build(s)
        if r:
            print(r[0].name, "shoe masses (g):", r[1])
