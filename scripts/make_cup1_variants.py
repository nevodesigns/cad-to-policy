"""CUP1 concept check: self-aligning pivot pads on the WG2 shoes (simulation concept, before the SolidWorks part).

Starts from variant_wg2parts_<shape>.xml (exact SolidWorks WG2 geometry) and adds:
  - jaw pivot pad: pin parallel to the jaw hinge (shoe z axis), PIN_OFFSET_J out from the jaw face, swing +-JAW_SWING,
    pad 16 x 30 x 3 mm (along finger x width x thickness), light return spring
  - fixed pivot pad: pin along the fixed shoe y axis (also parallel to the jaw hinge), PIN_OFFSET_F out from the
    fixed face, swing +-FIX_SWING, pad 20 x 30 x 3 mm
Pad mass 2 g each (PLA + TPU estimate, replaced by SolidWorks mass properties once modelled).
Usage: python scripts/make_cup1_variants.py   -> sim_exports/lab_v1/variant_cup1_{cup,cyl,box}.xml
"""
from pathlib import Path
import math
import mujoco

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "sim_exports" / "lab_v1"

PIN_OFFSET_J, PIN_OFFSET_F = 0.008, 0.004          # m, pin centre out from the shoe face
JAW_SWING, FIX_SWING = 65.0, 15.0                  # deg
PAD_T = 0.0015                                     # half thickness (3 mm pad incl. TPU)
PAD_MASS = 0.002
SPRING, DAMP = 0.002, 0.0005                       # N m/rad, N m s/rad (light return spring)
FRICTION = [0.9, 0.005, 0.0001]                    # TPU face


def add_pad(shoe, name, pin_pos, axis, normal_out, half_len_dir, half_len, half_w, swing):
    pad = shoe.add_body(name=name, pos=pin_pos)
    pad.add_joint(name=f"{name}_pin", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis,
                  range=[-math.radians(swing), math.radians(swing)], limited=True,
                  stiffness=SPRING, damping=DAMP, armature=1e-5)
    # pad plate: centre PAD_T further out along normal_out; sizes along (normal, length dir, axis)
    c = [PAD_T * n for n in normal_out]
    size = [0.0, 0.0, 0.0]
    for i in range(3):
        size[i] = PAD_T if abs(normal_out[i]) > 0.5 else (half_len if abs(half_len_dir[i]) > 0.5 else half_w)
    pad.add_geom(name=f"{name}_face", type=mujoco.mjtGeom.mjGEOM_BOX, pos=c, size=size, mass=PAD_MASS,
                 friction=FRICTION, contype=1, conaffinity=1, condim=3, rgba=[0.2, 0.2, 0.22, 1])
    return pad


def build(shape):
    src = LAB / f"variant_wg2parts_{shape}.xml"
    if not src.exists():
        return None
    spec = mujoco.MjSpec.from_file(str(src))
    b = {x.name: x for x in spec.bodies}
    # jaw shoe frame: hinge axis z, face normal -x at x = -16.6 mm, plate centre y -61, z 18.9 (mm)
    add_pad(b["wg1_jaw_shoe"], "cup1_jaw_pad", [-0.0166 - PIN_OFFSET_J, -0.061, 0.0189], [0, 0, 1],
            [-1, 0, 0], [0, 1, 0], 0.008, 0.015, JAW_SWING)
    # fixed shoe frame: hinge axis -y, face normal +x at x = -3.6 mm, plate centre z -89.5 mm
    add_pad(b["wg1_fixed_shoe"], "cup1_fixed_pad", [-0.0036 + PIN_OFFSET_F, 0.0, -0.0895], [0, 1, 0],
            [1, 0, 0], [0, 0, 1], 0.010, 0.015, FIX_SWING)
    spec.compile()
    out = LAB / f"variant_cup1_{shape}.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


if __name__ == "__main__":
    for s in ("cup", "cyl", "box"):
        r = build(s)
        if r:
            print(r.name)
