"""Build MuJoCo scene variants for the grasp benchmark.

Each variant = the exported SO-101 scene + one free test object + a finger-pad
contact setting. The C++ engine (engine/grasp_bench.cpp) loads these files and
randomizes object size, mass, offset and the transfer motion per trial.
"""
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "sim_exports" / "lab_v1" / "mujoco_scene.xml"
OUT = ROOT / "sim_exports" / "variants"

# name: (pad sliding friction, condim, torsional friction)
VARIANTS = {
    "stock": (0.6, 3, 0.005),
    "grippy_mu12_c4": (1.2, 4, 0.02),
    "grippy_mu12_c6": (1.2, 6, 0.02),
}
SHAPES = {"cyl": mujoco.mjtGeom.mjGEOM_CYLINDER, "box": mujoco.mjtGeom.mjGEOM_BOX}


def build(name, mu, condim, torsional, shape, half_width=None):
    """half_width (m): pad half-width along the radial direction (fixed pad y, moving pad z). Stock ~0.008/0.0075."""
    spec = mujoco.MjSpec.from_file(str(SRC))
    for g in spec.geoms:
        if g.name.endswith("finger_pad"):
            g.friction = [mu, torsional, 0.0001]
            g.condim = condim
            if half_width is not None:
                size = list(g.size)
                size[1 if g.name.endswith("fixed_finger_pad") else 2] = half_width
                g.size = size
    body = spec.worldbody.add_body(name="obj", pos=[0, 0, 0.5])
    body.add_freejoint(name="obj_free")
    size = [0.015, 0.02, 0] if shape == "cyl" else [0.015, 0.015, 0.015]
    body.add_geom(name="obj_geom", type=SHAPES[shape], size=size, mass=0.02,
                  friction=[0.8, torsional, 0.0001], condim=condim)
    spec.compile()  # validate
    # write next to the original so mesh paths (assets/) still resolve
    out = SRC.parent / f"variant_{name}_{shape}.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


def _mat2quat(Rm):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(Rm, dtype=float).reshape(9))
    return q


# pad frames: e_n = toward the object, e_r = radial (across the pad), e_l = along the finger
PAD_AXES = {
    "fixed_finger_pad": (np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])),
    "moving_finger_pad": (np.array([-1, 0, 0]), np.array([0, 0, 1]), np.array([0, 1, 0])),
}


def build_vgroove(name, shape, half_width, theta_deg, mu=0.6, condim=3, torsional=0.005):
    """Replace each pad's contact with two boxes forming a V-groove across the radial direction.

    half_width: total radial half-width of the new face (m). theta: groove flank angle.
    The original pad stays as a non-colliding marker so the TCP calibration is unchanged.
    The groove bottom sits on the original face plane; the outer lips protrude H*sin(theta).
    """
    th = np.radians(theta_deg)
    spec = mujoco.MjSpec.from_file(str(SRC))
    pads = [g for g in spec.geoms if g.name.endswith("finger_pad")]
    for g in pads:
        key = "fixed_finger_pad" if g.name.endswith("fixed_finger_pad") else "moving_finger_pad"
        e_n, e_r, e_l = PAD_AXES[key]
        size = np.array(g.size, dtype=float)
        hn = float(abs(size @ np.abs(e_n)))
        hl = float(abs(size @ np.abs(e_l)))
        H = half_width
        body = g.parent if hasattr(g, "parent") else None
        for side in (+1, -1):
            b_r = np.cos(th) * e_r + side * np.sin(th) * e_n
            b_n = np.cos(th) * e_n - side * np.sin(th) * e_r
            c = hn * e_n - hn * b_n + side * (H / 2) * b_r
            Rm = np.column_stack([b_n, b_r, e_l])
            body.add_geom(name=f"{g.name}_v{'a' if side > 0 else 'b'}", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[hn, H / 2, hl], pos=list(np.array(g.pos) + c), quat=list(_mat2quat(Rm)),
                          friction=[mu, torsional, 0.0001], condim=condim, contype=1, conaffinity=1,
                          priority=2, group=3, solref=list(g.solref), solimp=list(g.solimp))
        g.contype = 0
        g.conaffinity = 0
    body = spec.worldbody.add_body(name="obj", pos=[0, 0, 0.5])
    body.add_freejoint(name="obj_free")
    osize = [0.015, 0.02, 0] if shape == "cyl" else [0.015, 0.015, 0.015]
    body.add_geom(name="obj_geom", type=SHAPES[shape], size=osize, mass=0.02,
                  friction=[0.8, torsional, 0.0001], condim=condim)
    spec.compile()
    out = SRC.parent / f"variant_{name}_{shape}.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


# WG1 bolt-on shoes, dimensions from cad/WG1_*_shoe.SLDPRT (8 Dec 2026), mapped into the body frames.
# PLA density 1240 kg/m3: jaw shoe 21.93 cm3 -> 27.2 g, fixed shoe 16.31 cm3 -> 20.2 g.
WG1 = {
    "jaw": {"plate": ((-15.1, -61.0, 18.9), (1.5, 23.0, 19.0)),
            "sleeve": ((-3.8, -59.5, 18.9), (12.8, 24.5, 12.0)),
            "com": (-5.2, -62.2, 18.9), "mass": 0.0272},
    "fixed": {"plate": ((-5.1, 0.0, -89.5), (1.5, 19.0, 17.5)),
              "sleeve": ((-15.9, 0.0, -88.5), (12.3, 11.0, 18.5)),
              "com": (-15.0, 0.0, -90.1), "mass": 0.0202},
}

# WG2 (rounded profiles, pocket lead-in, TPU recess, NEVO engraving): same contact geometry as WG1,
# new mass/CoM from cad/WG2_*_shoe.SLDPRT: jaw 20.13 cm3 -> 25.0 g, fixed 14.55 cm3 -> 18.0 g (PLA 1.24).
WG2 = {
    "jaw": dict(WG1["jaw"], com=(-4.14, -61.8, 18.9), mass=0.0250),
    "fixed": dict(WG1["fixed"], com=(-16.07, 0.0, -90.0), mass=0.0180),
}


def build_wg1(name, shape, mu=0.6, condim=3, torsional=0.005, shoes=WG1, recalibrate_tcp=False):
    """Stock SO-101 + WG1 shoes as welded child bodies (collision boxes from CAD, real mass)."""
    spec = mujoco.MjSpec.from_file(str(SRC))
    pads = {("jaw" if g.name.endswith("moving_finger_pad") else "fixed"): g
            for g in spec.geoms if g.name.endswith("finger_pad")}
    for key, g in pads.items():
        sh = shoes[key]
        parent = g.parent
        child = parent.add_body(name=f"wg1_{key}_shoe", pos=[0, 0, 0])
        half_ext = np.array(sh["sleeve"][1]) / 1000
        m = sh["mass"]
        child.explicitinertial = True
        child.mass = m
        child.ipos = list(np.array(sh["com"]) / 1000)
        a, b, c = 2 * half_ext
        child.inertia = [m / 12 * (b * b + c * c), m / 12 * (a * a + c * c), m / 12 * (a * a + b * b)]
        for part_name in ("plate", "sleeve"):
            pos, half = sh[part_name]
            child.add_geom(name=f"wg1_{key}_{part_name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           size=list(np.array(half) / 1000), pos=list(np.array(pos) / 1000),
                           friction=[mu, torsional, 0.0001], condim=condim, contype=1, conaffinity=1,
                           priority=2, group=3, solref=list(g.solref), solimp=list(g.solimp))
        g.contype = 0  # stock pad becomes a TCP marker only
        g.conaffinity = 0
        if recalibrate_tcp:  # put the marker on the shoe's face plate: TCP = true centre between the new faces
            ppos, phalf = sh["plate"]
            g.pos = list(np.array(ppos) / 1000)
            g.size = list(np.array(phalf) / 1000)
        elif key == "fixed":  # extend the marker so the planner's fingertip reach matches the longer shoe
            size = list(g.size)
            size[2] = abs(-107.0 / 1000 - g.pos[2])
            g.size = size
    # the shoes enclose the stock fingers: stop shoe-vs-own-finger contacts
    for key, g in pads.items():
        spec.add_exclude(bodyname1=g.parent.name, bodyname2=f"wg1_{key}_shoe")
    spec.add_exclude(bodyname1=pads["fixed"].parent.name, bodyname2="wg1_jaw_shoe")
    spec.add_exclude(bodyname1=pads["jaw"].parent.name, bodyname2="wg1_fixed_shoe")
    body = spec.worldbody.add_body(name="obj", pos=[0, 0, 0.5])
    body.add_freejoint(name="obj_free")
    osize = [0.015, 0.02, 0] if shape == "cyl" else [0.015, 0.015, 0.015]
    body.add_geom(name="obj_geom", type=SHAPES[shape], size=osize, mass=0.02,
                  friction=[0.8, torsional, 0.0001], condim=condim)
    spec.compile()
    out = SRC.parent / f"variant_{name}_{shape}.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


V_STUDY = [(18, 0), (18, 10), (18, 20), (18, 30)]  # (half_width_mm, theta_deg); theta 0 = flat wide face

# pad-width proxy study (stock contact params, wider faces along the radial direction)
WIDTHS_MM = [12, 16, 20, 25]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (mu, cd, tor) in VARIANTS.items():
        for shape in SHAPES:
            print(build(name, mu, cd, tor, shape).name)
    for w in WIDTHS_MM:
        for shape in SHAPES:
            print(build(f"wide{w}", 0.6, 3, 0.005, shape, half_width=w / 1000).name)
    for shape in SHAPES:
        print(build_wg1("wg1", shape).name)
        print(build_wg1("wg1tcp", shape, recalibrate_tcp=True).name)
        print(build_wg1("wg2tcp", shape, shoes=WG2, recalibrate_tcp=True).name)
    for hw, th in V_STUDY:
        for shape in SHAPES:
            print(build_vgroove(f"v{hw}_t{th}", shape, hw / 1000, th).name)
