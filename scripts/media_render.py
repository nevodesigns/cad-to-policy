"""HD media renders of benchmark trials (stills + side-by-side video).

Usage: python media_render.py <out_dir> <label_a> <scene_a.xml> <dump_a.csv> <label_b> <scene_b.xml> <dump_b.csv> <obj_scale>
Writes: <out>/frame_<label>_<k>.png (1920x1080), <out>/side_by_side_<k>.png, <out>/side_by_side.mp4
"""
import sys
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
import os
TITLE_A = os.environ.get("TITLE_A", "Stock SO-101 fingers")
TITLE_B = os.environ.get("TITLE_B", "WG2 finger shoes")
SUB_A, SUB_B = os.environ.get("SUB_A", ""), os.environ.get("SUB_B", "")


SHOE_DIR = Path(__file__).resolve().parent.parent / "cad"


def add_real_shoes(spec):
    """Show the real WG2 CAD shape (visual only) on the shoe bodies; the tested collision boxes stay hidden."""
    bodies = {b.name: b for b in spec.bodies}
    if "wg1_jaw_shoe" not in bodies or not (SHOE_DIR / "WG2_jaw_shoe_partframe.stl").exists():
        return False
    wrist = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname.startswith("wrist_roll_follower"))
    jawm = next(g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname.startswith("moving_jaw"))
    qM = np.zeros(4); mujoco.mju_mat2Quat(qM, np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float).reshape(9))
    qJ = np.zeros(4); mujoco.mju_mulQuat(qJ, np.array(jawm.quat, float), qM)
    for key, stl, pos, quat in [("jaw", "WG2_jaw_shoe_partframe.stl", list(jawm.pos), list(qJ)),
                                ("fixed", "WG2_fixed_shoe_partframe.stl", list(wrist.pos), list(wrist.quat))]:
        spec.add_mesh(name=f"wg2_{key}_mesh", file=str(SHOE_DIR / stl), scale=[0.001, 0.001, 0.001])
        bodies[f"wg1_{key}_shoe"].add_geom(name=f"wg2_{key}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"wg2_{key}_mesh",
                                           pos=pos, quat=quat, group=2, contype=0, conaffinity=0, rgba=[0.98, 0.74, 0.08, 1])
    return True


def prep(xml, scale):
    spec = mujoco.MjSpec.from_file(xml)
    real = add_real_shoes(spec)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H
    spec.visual.quality.offsamples = 8
    spec.visual.quality.shadowsize = 8192
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.1, 0.1, 0.1]
    spec.worldbody.add_light(pos=[0.5, -0.6, 1.0], dir=[-0.45, 0.45, -0.75], diffuse=[0.75, 0.75, 0.72],
                             specular=[0.3, 0.3, 0.3], castshadow=True)
    spec.worldbody.add_light(pos=[-0.6, -0.4, 0.8], dir=[0.6, 0.3, -0.7], diffuse=[0.3, 0.32, 0.38], castshadow=False)
    tex = spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.16, 0.17, 0.19], rgb2=[0.13, 0.14, 0.16], width=512, height=512)
    mat = spec.add_material(name="floor_mat", reflectance=0.12, texrepeat=[8, 8])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    for g in spec.geoms:
        if g.name.endswith("ground_plane") or (g.type == mujoco.mjtGeom.mjGEOM_PLANE and g.group == 2):
            g.material = "floor_mat"; g.size = [1.5, 1.5, 0.05]
        if g.name.startswith("wg1_"):
            if real:
                g.group = 3                                  # hidden: collision boxes used by the physics
            else:
                g.group = 2; g.rgba = [0.98, 0.74, 0.08, 1]
        if g.name == "obj_geom":
            g.rgba = [0.86, 0.12, 0.08, 1]
        if g.name.endswith("_pad_hull"):
            g.rgba = [0.05, 0.75, 0.85, 1]                   # pivot pads (teal) so they stand out from the shoes
        if g.name.startswith("cup_wall_geom") or (g.name == "obj_geom" and any(x.name.startswith("cup_wall_geom") for x in spec.geoms)):
            g.rgba = [0.96, 0.94, 0.88, 1]                   # paper cup
    m = spec.compile()
    og = m.geom("obj_geom").id
    m.geom_size[og] *= scale
    return m, mujoco.MjData(m)


def render_seq(m, d, rows, idx, lookat, az, el, dist):
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera(); cam.lookat[:] = lookat; cam.azimuth, cam.elevation, cam.distance = az, el, dist
    opt = mujoco.MjvOption()
    out = []
    for k in idx:
        d.qpos[:] = rows[k, 1:]; mujoco.mj_forward(m, d)
        r.update_scene(d, cam, opt)
        out.append(r.render().copy())
    r.close()
    return out


def label(img, text, sub):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    try:
        f1, f2 = ImageFont.truetype("arialbd.ttf", 58), ImageFont.truetype("arial.ttf", 38)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    dr.rectangle([0, 0, W, 150], fill=(10, 12, 16))
    dr.text((48, 22), text, font=f1, fill=(255, 255, 255)); dr.text((50, 92), sub, font=f2, fill=(200, 205, 215))
    return np.asarray(im)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    la, xa, da, lb, xb, db, scale = sys.argv[2:9]; scale = float(scale)
    ra, rb = np.loadtxt(da, delimiter=","), np.loadtxt(db, delimiter=",")
    n = max(len(ra), len(rb))   # pad the shorter run with its last pose so both play to the end
    pad = lambda r: np.vstack([r, np.repeat(r[-1:], n - len(r), axis=0)]) if len(r) < n else r
    ra, rb = pad(ra), pad(rb)
    ma, dda = prep(xa, scale); mb, ddb = prep(xb, scale)
    oq = ma.jnt_qposadr[ma.body_jntadr[ma.body("obj").id]]
    lookat = ra[0, 1 + oq:1 + oq + 3].copy(); lookat[2] = 0.07
    err_txt = sys.argv[11] if len(sys.argv) > 11 else "11.6 mm"
    view = dict(lookat=lookat, az=float(sys.argv[9]) if len(sys.argv) > 9 else 135,
                el=float(sys.argv[10]) if len(sys.argv) > 10 else -18, dist=0.42)
    # stills at key moments (fractions of the trial)
    keys = {"1_approach": 0.18, "2_close": 0.36, "3_lift": 0.52, "4_swing": 0.8, "5_end": 0.99}
    idx = [int(f * (n - 1)) for f in keys.values()]
    fa = render_seq(ma, dda, ra, idx, **view); fb = render_seq(mb, ddb, rb, idx, **view)
    for (name, _), a, b in zip(keys.items(), fa, fb):
        imageio.imwrite(out / f"frame_{la}_{name}.png", a); imageio.imwrite(out / f"frame_{lb}_{name}.png", b)
        sa = label(a, TITLE_A, SUB_A or "same pick, same " + err_txt + " aiming error")
        sb = label(b, TITLE_B, SUB_B or "same pick, same " + err_txt + " aiming error")
        imageio.imwrite(out / f"side_by_side_{name}.png", np.hstack([sa, sb]))
    # video: every dump row (10 sim steps = 20 ms), side by side at 1920x540
    all_idx = list(range(0, n))
    va = render_seq(ma, dda, ra, all_idx, **view); vb = render_seq(mb, ddb, rb, all_idx, **view)
    small = lambda x: np.asarray(Image.fromarray(x).resize((W // 2, H // 2), Image.LANCZOS))
    frames = [np.hstack([small(label(a, TITLE_A, SUB_A or err_txt + " aiming error")),
                         small(label(b, TITLE_B, SUB_B or err_txt + " aiming error"))]) for a, b in zip(va, vb)]
    imageio.mimwrite(out / "side_by_side.mp4", frames, fps=50, codec="libx264", quality=9, pixelformat="yuv420p",
                     macro_block_size=8)
    print("done", out)


if __name__ == "__main__":
    main()
