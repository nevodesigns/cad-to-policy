"""CUP1 pivot pads from the SolidWorks parts (replaces the concept boxes of make_cup1_variants.py).

Geometry source (SolidWorks 2025, native features, no Combine):
  cad/cup1/CUP1_{jaw,fixed}_pivot_pad.SLDPRT  -> *_partframe.stl (exported, shifted to positive space)
  cad/cup1/CUP1_{jaw,fixed}_shoe.SLDPRT       (WG2 shoes + clevis, 2 mm dowel)
Pad part frame: pin axis +Z, grip face at y = 0 with normal +Y, pin centre at y = -6.5 mm, length along X.
Clevis pin positions (shoe body frame, from the SolidWorks clevis features):
  jaw:   pin 4.5 mm out from the face  -> (-21.1, -61.0, 18.9) mm, axis body z
  fixed: pin 3.5 mm out from the face  -> (-0.1, 0, -89.5) mm,    axis body y
Collision: convex hull of the pad plate (STL vertices of the 3 mm plate, fillets included), mesh contact like the
WG2 parts scenes. A non-colliding box 'cup1_fixed_pad_face' with the plate size is kept for the bench planner.
Mass from SolidWorks volume x PLA 1.24 g/cm3 (inertia from the full pad hull). Swing limits from the clash with
the shoe face: jaw +-55 deg, fixed +-15 deg. Return spring as in the concept (not modelled in CAD yet).
The clevis cheeks sit behind the pad and are left out of the collision model.
Usage: python scripts/make_cup1real_variants.py -> sim_exports/lab_v1/variant_cup1real_{cup,cyl,box}.xml
"""
from pathlib import Path
import math
import sys
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from make_wg2parts_variants import read_stl  # noqa: E402

LAB = ROOT / "sim_exports" / "lab_v1"
PADS = ROOT / "cad" / "cup1"
PLA = 1.24e-3                       # g/mm3
SPRING, DAMP = 0.002, 0.0005
FRICTION = [0.9, 0.005, 0.0001]
T, PIN_BACK, W = 3.0, 3.5, 30.0

PADDEF = {
    # key: (length mm, volume mm3, pin pos in shoe body (m), body axes for pad X, Y, Z, swing deg)
    "jaw":   (16.0, 1759.6, [-0.0211, -0.061, 0.0189], ([0, 1, 0], [-1, 0, 0], [0, 0, 1]), 55.0),
    "fixed": (20.0, 2118.5, [-0.0001, 0.0, -0.0895],  ([0, 0, 1], [1, 0, 0], [0, 1, 0]), 15.0),
}


def pad_points(key):
    L = PADDEF[key][0]
    v = read_stl(PADS / f"CUP1_{key}_pivot_pad_partframe.stl").reshape(-1, 3)
    v = np.unique(v.round(6), axis=0)
    # undo the positive-space shift: part x -L/2..L/2, y -(T+PIN_BACK+R)..0, z -W/2..W/2
    v = v - np.array([L / 2, v[:, 1].max(), W / 2])
    v[:, 1] += T + PIN_BACK                      # origin at the pin centre
    return v                                     # mm, pad frame


def to_shoe(v_mm, axes):
    Rm = np.array(axes, float).T                 # columns = where pad X, Y, Z point in the shoe body
    return (v_mm / 1000.0) @ Rm.T


def build(shape):
    src = LAB / f"variant_wg2parts_{shape}.xml"
    if not src.exists():
        return None
    spec = mujoco.MjSpec.from_file(str(src))
    b = {x.name: x for x in spec.bodies}
    for key, shoe in (("jaw", "wg1_jaw_shoe"), ("fixed", "wg1_fixed_shoe")):
        L, vol, pin, axes, swing = PADDEF[key]
        v = pad_points(key)
        plate = v[v[:, 1] >= PIN_BACK - 1e-6]      # the 3 mm grip plate
        name = f"cup1_{key}_pad"
        spec.add_mesh(name=f"{name}_plate_mesh", uservert=to_shoe(plate, axes).ravel().tolist())
        spec.add_mesh(name=f"{name}_full_mesh", uservert=to_shoe(v, axes).ravel().tolist())
        body = b[shoe].add_body(name=name, pos=pin)
        body.add_joint(name=f"{name}_pin", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axes[2],
                       range=[-math.radians(swing), math.radians(swing)], limited=True,
                       stiffness=SPRING, damping=DAMP, armature=1e-5)
        body.add_geom(name=f"{name}_mass", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_full_mesh",
                      mass=vol * PLA / 1000.0, contype=0, conaffinity=0, group=3)
        body.add_geom(name=f"{name}_hull", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_plate_mesh",
                      mass=0, friction=FRICTION, contype=1, conaffinity=1, condim=3, rgba=[0.2, 0.2, 0.22, 1])
        # planner helper (no contact): box with the plate size, centred on the plate
        c = to_shoe(np.array([[0.0, PIN_BACK + T / 2, 0.0]]), axes)[0]
        half = np.abs(to_shoe(np.array([[L / 2, T / 2, W / 2]]), axes)[0])
        body.add_geom(name=f"{name}_face", type=mujoco.mjtGeom.mjGEOM_BOX, pos=c.tolist(), size=half.tolist(),
                      mass=0, contype=0, conaffinity=0, group=4)
    spec.compile()
    out = LAB / f"variant_cup1real_{shape}.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


if __name__ == "__main__":
    for s in ("cup", "cyl", "box"):
        r = build(s)
        if r:
            print(r.name)
