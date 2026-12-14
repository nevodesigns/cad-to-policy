"""Side-by-side video of the two trained ACT policies (stock demos vs WG2 demos) on the same placements.

Each clip replays one held-out placement from the evaluation (same seed, same random draws as
eval_policy.py), runs both policies closed loop, and renders the front camera at a higher resolution
than the policy sees. Labels and the outcome are drawn on each half.

Usage (run with .venv_lerobot):
  python policy_side_by_side.py <ckpt_stock> <ckpt_wg2> <eval_seed> <out_mp4> <ep> [<ep> ...]
"""
import math, sys
from pathlib import Path
import numpy as np
import mujoco
import torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policy import load_policy, ROOT, FPS, IMG, TASK, STEPS  # noqa: E402

W = 540  # video render size per side


def placements(seed, n):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = rng.uniform(0.8, 1.2); mass = rng.uniform(0.02, 0.06)
        r, th = rng.uniform(0.16, 0.25), -math.pi / 2 + rng.uniform(-0.6, 0.6)
        out.append((s, mass, r * math.cos(th), r * math.sin(th)))
    return out


def rollout(ckpt, variant, place, device):
    policy, pre, post = load_policy(ckpt, device)
    m = mujoco.MjModel.from_xml_path(str(ROOT / "sim_exports" / "lab_v1" / f"demo_{variant}_cyl.xml"))
    m.vis.global_.offwidth = max(W, 640); m.vis.global_.offheight = max(W, 640)
    d = mujoco.MjData(m)
    acts = [next(i for i in range(m.nu) if m.actuator(i).name.endswith(f"___{k}")) for k in range(1, 7)]
    qadr = [m.jnt_qposadr[m.actuator_trnid[a][0]] for a in acts]
    obj = m.body("obj").id; oq = m.jnt_qposadr[m.body_jntadr[obj]]; og = m.geom("obj_geom").id
    size0, mass0, in0 = m.geom_size[og].copy(), float(m.body_mass[obj]), m.body_inertia[obj].copy()
    s, mass, ox, oy = place
    m.geom_size[og] = size0 * s
    m.geom_rbound[og] = math.hypot(m.geom_size[og][0], m.geom_size[og][1])
    m.geom_aabb[og][3:] = [m.geom_size[og][0], m.geom_size[og][0], m.geom_size[og][1]]
    m.body_mass[obj] = mass; m.body_inertia[obj] = in0 * (mass / mass0) * s * s
    mujoco.mj_setConst(m, d)
    hh = m.geom_size[og][1]
    d.qpos[oq:oq + 7] = [ox, oy, hh + 0.0005, 1, 0, 0, 0]
    q0 = [0.0] * 5 + [math.radians(68.7553)]
    for i, a in enumerate(acts):
        d.qpos[qadr[i]] = q0[i]; d.ctrl[a] = q0[i]
    mujoco.mj_forward(m, d)
    small = mujoco.Renderer(m, IMG, IMG); big = mujoco.Renderer(m, W, W)
    spf = int(round(1.0 / FPS / m.opt.timestep))
    policy.reset()
    frames = []
    to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    for _ in range(STEPS):
        state = np.array([math.degrees(d.qpos[j]) for j in qadr], np.float32)
        small.update_scene(d, camera="front"); f = small.render().copy()
        small.update_scene(d, camera="wrist"); w = small.render().copy()
        big.update_scene(d, camera="front"); frames.append(big.render().copy())
        batch = {"observation.state": torch.from_numpy(state).unsqueeze(0),
                 "observation.images.front": to_t(f), "observation.images.wrist": to_t(w), "task": [TASK]}
        with torch.inference_mode():
            act = post(policy.select_action(pre(batch))).squeeze(0).float().cpu().numpy()
        for i, a in enumerate(acts):
            d.ctrl[a] = math.radians(float(act[i]))
        for _ in range(spf):
            mujoco.mj_step(m, d)
    lift = float(d.xpos[obj][2] - hh)
    return frames, lift > 0.035, lift


def label(img, title, sub, ok, final):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    try:
        f1 = ImageFont.truetype("arialbd.ttf", 26); f2 = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    dr.rectangle([0, 0, W, 64], fill=(0, 0, 0))
    dr.text((14, 6), title, font=f1, fill=(255, 255, 255)); dr.text((14, 38), sub, font=f2, fill=(200, 200, 200))
    if final:
        txt, col = ("LIFTED", (40, 200, 90)) if ok else ("MISSED", (230, 60, 50))
        dr.rectangle([W - 150, W - 56, W - 10, W - 12], fill=col)
        dr.text((W - 136, W - 50), txt, font=f1, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    ck_s, ck_w, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    eps = [int(e) for e in sys.argv[5:]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pl = placements(seed, max(eps) + 1)
    video = []
    for e in eps:
        fs, oks, ls = rollout(ck_s, "stock", pl[e], device)
        fw, okw, lw = rollout(ck_w, "wg2tcp", pl[e], device)
        print(f"ep {e}: stock {'ok' if oks else 'miss'} {ls*1000:.1f} mm | wg2 {'ok' if okw else 'miss'} {lw*1000:.1f} mm", flush=True)
        n = len(fs)
        for t in range(n + 15):   # hold the last frame 1.5 s
            k = min(t, n - 1); fin = t >= n - 1
            a = label(fs[k], "Stock fingers", f"policy trained on stock demos | test {e}", oks, fin)
            b = label(fw[k], "WG2 shoes", f"policy trained on WG2 demos | test {e}", okw, fin)
            video.append(np.hstack([a, np.full((W, 6, 3), 255, np.uint8), b]))
        if e == eps[0]:
            imageio.imwrite(out.with_name(out.stem + "_still.png"), video[-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out, video, fps=FPS, codec="libx264", macro_block_size=2, quality=8)
    print("wrote", out, len(video), "frames")


if __name__ == "__main__":
    main()
