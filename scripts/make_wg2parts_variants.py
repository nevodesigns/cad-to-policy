"""WG2 scene variants with the SolidWorks shoe geometry split into convex pieces for collision.

MuJoCo collides with the convex hull of a mesh. A single hull of a WG2 shoe fills the step between the
wide face plate and the narrower sleeve, which the printed part does not have. Here each shoe STL
(cad/WG2_*_shoe_partframe.stl, exported from SolidWorks) is cut by a plane at the back of the face plate:
  - face-plate piece: the plate and its contact face (the TPU recess is filled, as a fitted pad would be)
  - sleeve piece: the part around the finger (its pocket is filled by the finger anyway)
Each piece becomes its own convex collision geom, so the step stays empty. Mass and centre of mass stay
the explicit SolidWorks values.

Usage: python scripts/make_wg2parts_variants.py
Writes sim_exports/lab_v1/variant_wg2parts_{cyl,box,cup}.xml
"""
from pathlib import Path
import struct
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "sim_exports" / "lab_v1"
CAD = ROOT / "cad"
FRICTION = [0.6, 0.005, 0.0001]


def read_stl(path):
    """Triangles (n, 3, 3) from a binary or ASCII STL."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0] if len(data) > 84 else 0
    if 84 + 50 * n == len(data):
        rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
        return rec["v"].astype(float)
    pts = [list(map(float, l.split()[1:4])) for l in data.decode("ascii", "ignore").splitlines() if l.strip().startswith("vertex")]
    return np.array(pts, float).reshape(-1, 3, 3)


def split_points(tris, axis, c):
    """Vertex clouds of the two sides of the plane x[axis] = c, including edge crossing points."""
    lo, hi = [], []
    for t in tris:
        for p in t:
            (lo if p[axis] <= c else hi).append(p)
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            if (a[axis] - c) * (b[axis] - c) < 0:
                s = (c - a[axis]) / (b[axis] - a[axis])
                q = a + s * (b - a)
                lo.append(q); hi.append(q)
    return np.unique(np.round(np.array(lo), 6), axis=0), np.unique(np.round(np.array(hi), 6), axis=0)


def to_body(points_mm, pos, quat):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    return (points_mm / 1000.0) @ R.reshape(3, 3).T + np.asarray(pos, float)


def build(shape):
    src = LAB / f"variant_wg2tcp_{shape}.xml"
    if not src.exists():
        return None
    spec = mujoco.MjSpec.from_file(str(src))
    bodies = {b.name: b for b in spec.bodies}
    geoms = {g.name: g for g in spec.geoms}
    wrist = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname.startswith("wrist_roll_follower"))
    jawm = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname.startswith("moving_jaw"))
    qM = np.zeros(4); mujoco.mju_mat2Quat(qM, np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float).reshape(9))
    qJ = np.zeros(4); mujoco.mju_mulQuat(qJ, np.array(jawm.quat, float), qM)
    report = {}
    for key, stl, pos, quat in [("jaw", "WG2_jaw_shoe_partframe.stl", list(jawm.pos), list(qJ)),
                                ("fixed", "WG2_fixed_shoe_partframe.stl", list(wrist.pos), list(wrist.quat))]:
        plate = geoms[f"wg1_{key}_plate"]; sleeve = geoms[f"wg1_{key}_sleeve"]
        # plate normal = its thinnest axis; in the shoe body frame this is x for both shoes
        axis = int(np.argmin(plate.size))
        face_side = np.sign(plate.pos[axis] - sleeve.pos[axis])       # plate lies on this side of the sleeve
        cut = plate.pos[axis] - face_side * plate.size[axis]            # back of the face plate
        tris = to_body(read_stl(CAD / stl).reshape(-1, 3), pos, quat).reshape(-1, 3, 3)
        lo, hi = split_points(tris, axis, cut)
        plate_pts, sleeve_pts = (lo, hi) if face_side < 0 else (hi, lo)
        for g in (plate, sleeve):
            g.contype, g.conaffinity, g.group = 0, 0, 3
        for part, pts in (("plate", plate_pts), ("sleeve", sleeve_pts)):
            mesh = spec.add_mesh(name=f"wg2_{key}_{part}_mesh")
            mesh.uservert = pts.reshape(-1).tolist()
            bodies[f"wg1_{key}_shoe"].add_geom(name=f"wg2_{key}_{part}", type=mujoco.mjtGeom.mjGEOM_MESH,
                                               meshname=f"wg2_{key}_{part}_mesh", contype=1, conaffinity=1, condim=3,
                                               friction=FRICTION, mass=0, rgba=[0.98, 0.74, 0.08, 1])
            report[f"{key}_{part}"] = len(pts)
    m = spec.compile()
    out = LAB / f"variant_wg2parts_{shape}.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    masses = [round(1000 * float(m.body_mass[m.body(f"wg1_{k}_shoe").id]), 1) for k in ("jaw", "fixed")]
    return out, masses, report


if __name__ == "__main__":
    for s in ("cyl", "box", "cup"):
        r = build(s)
        if r:
            print(r[0].name, "shoe masses (g):", r[1], "points per piece:", r[2])
