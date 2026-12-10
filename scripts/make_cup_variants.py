"""Paper cup test object for the SO-101 grasp benchmark (stock fingers and WG2 shoes).

The cup is a free body with a thin base and a tapered wall made of N panels. Each panel sits on a
radial slide joint with a spring, so a squeeze dents the wall locally and the dent can be measured.
Wall stiffness, damping and armature are set per run by engine/cup_bench.cpp.

Nominal cup (assumed, small paper cup; change the constants to match a measured cup):
  bottom diameter 38 mm, top (rim) diameter 50 mm, height 55 mm, mass 5 g (1 g base + 4 g wall).
  The rim must fit inside both grippers fully open (stock about 59 mm, WG2 about 75 mm).
Contacts: cup geoms use priority 1 and solref 0.004 so a 5 g body does not sink into the table under a
few newtons of grip (MuJoCo's default contact softness scales with the body's mass).

Usage: python scripts/make_cup_variants.py
Writes sim_exports/lab_v1/variant_stock_cup.xml and variant_wg2tcp_cup.xml.
"""
from pathlib import Path
import math
import mujoco

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "sim_exports" / "lab_v1"

R_BOTTOM, R_TOP, HEIGHT = 0.019, 0.025, 0.055
N_PANELS = 24
WALL_HALF_T = 0.0005          # collision half-thickness of a wall panel (m)
MASS_BASE, MASS_WALL = 0.001, 0.004
FRICTION = [0.6, 0.005, 0.0001]
CONTACT = dict(priority=1, solref=[0.004, 1.0])
DENT_MAX = 0.015              # panel travel limit (m)
WALL_LIFT = 0.0015            # wall starts just above the base, so only the base rests on the table


def add_cup(spec):
    cup = spec.worldbody.add_body(name="obj", pos=[0, 0, 0.5])
    cup.add_freejoint(name="obj_free")
    cup.add_geom(name="obj_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[R_BOTTOM, WALL_HALF_T, 0],
                 pos=[0, 0, WALL_HALF_T], mass=MASS_BASE, friction=FRICTION, contype=2, conaffinity=1, **CONTACT)
    alpha = math.atan2(R_TOP - R_BOTTOM, HEIGHT)          # wall taper
    r_mid = 0.5 * (R_BOTTOM + R_TOP)
    half_len = 0.5 * (HEIGHT - 2 * WALL_LIFT) / math.cos(alpha)
    half_w = 0.5 * 2 * math.pi * r_mid / N_PANELS
    for i in range(N_PANELS):
        th = 2 * math.pi * i / N_PANELS
        p = cup.add_body(name=f"cup_panel_{i}", pos=[r_mid * math.cos(th), r_mid * math.sin(th), 0.5 * HEIGHT + WALL_LIFT],
                         quat=[math.cos(th / 2), 0, 0, math.sin(th / 2)])   # local x = radial outward
        p.add_joint(name=f"cup_wall_{i}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0],  # + = dent inward
                    range=[-0.001, DENT_MAX], limited=True)
        p.add_geom(name=f"cup_wall_geom_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[WALL_HALF_T, half_w, half_len],
                   quat=[math.cos(alpha / 2), 0, math.sin(alpha / 2), 0],   # tilt: top leans outward
                   mass=MASS_WALL / N_PANELS, friction=FRICTION, contype=2, conaffinity=1, **CONTACT)
    return cup


def build(variant):
    spec = mujoco.MjSpec.from_file(str(LAB / f"variant_{variant}_cyl.xml"))
    spec.delete(spec.body("obj"))
    add_cup(spec)
    spec.compile()
    out = LAB / f"variant_{variant}_cup.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


if __name__ == "__main__":
    for v in ("stock", "wg2tcp"):
        print(build(v))
