"""Closed-loop evaluation of a trained LeRobot policy on the SO-101 pick task in local MuJoCo.

Same task distribution as gen_demos.py (object radius 0.16 to 0.25 m, bearing +/-0.6 rad,
scale 0.8 to 1.2, mass 20 to 60 g), but a held-out seed. The policy sees what the demos recorded:
joint state in degrees plus the front and wrist cameras at 224x224, and outputs joint targets
in degrees at 10 Hz. Success = object lifted more than 35 mm above its rest height at the end.

Usage (run with .venv_lerobot):
  python eval_policy.py <checkpoint_dir> <variant: stock|wg2tcp> <n_episodes> <seed> [out_json] [--video N]
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import mujoco
import torch
from gen_demos import set_object_size

ROOT = Path(__file__).resolve().parent.parent
FPS, IMG = 10, 224
SHAPE = os.environ.get("OBJ_SHAPE", "cyl")   # "cyl" (default) or "box"
TASK = "pick up the red box and lift it" if SHAPE == "box" else "pick up the red cylinder and lift it"
STEPS = 70          # 7 s, demos are 5.1 s; extra time lets a slow policy finish
DIAG = os.environ.get("DIAG") == "1"   # extra per-episode diagnostics (contacts, push, time to grasp); off by default


def load_policy(ckpt, device):
    """Load policy + its pre/post processors (LeRobot >= 0.4 keeps normalisation in processors)."""
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=ckpt)
    return policy, pre, post


def main():
    ckpt, variant, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    out_json = Path(sys.argv[5]) if len(sys.argv) > 5 and not sys.argv[5].startswith("--") else None
    n_video = int(sys.argv[sys.argv.index("--video") + 1]) if "--video" in sys.argv else 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, pre, post = load_policy(ckpt, device)

    # EVAL_SCENE=<name> evaluates in demo_<name>_<shape>.xml instead (same cameras, different collision geometry,
    # see make_mesh_eval_scenes.py); the variant still selects the policy's training data stats
    scene = ROOT / "sim_exports" / "lab_v1" / f"demo_{os.environ.get('EVAL_SCENE', variant)}_{SHAPE}.xml"
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
    acts = [next(i for i in range(m.nu) if m.actuator(i).name.endswith(f"___{k}")) for k in range(1, 7)]
    qadr = [m.jnt_qposadr[m.actuator_trnid[a][0]] for a in acts]
    obj = m.body("obj").id; oq = m.jnt_qposadr[m.body_jntadr[obj]]; og = m.geom("obj_geom").id
    size0, mass0, inertia0 = m.geom_size[og].copy(), float(m.body_mass[obj]), m.body_inertia[obj].copy()
    rend = mujoco.Renderer(m, IMG, IMG)
    rng = np.random.default_rng(seed)
    bname = lambda b: m.body(b).name
    side = {}   # body id -> "moving" / "fixed" / "robot"
    for b in range(m.nbody):
        n_ = bname(b)
        if n_.endswith("__jaw") or n_ == "wg1_jaw_shoe":
            side[b] = "moving"
        elif n_.endswith("__gripper") or n_ == "wg1_fixed_shoe":
            side[b] = "fixed"
        elif "__" in n_:
            side[b] = "robot"
    pads = [i for i in range(m.ngeom) if m.geom(i).name.endswith(("__fixed_finger_pad", "__moving_finger_pad"))
            or m.geom(i).name in ("wg1_fixed_plate", "wg1_jaw_plate", "wg2_fixed_plate", "wg2_jaw_plate",
                                  "fixed_finger_pad_asmesh", "moving_finger_pad_asmesh")]
    pads = [i for i in pads if m.geom_contype[i] or m.geom_conaffinity[i]]   # collision pads only (WG2 scene keeps the stock pads as visuals)

    spf = int(round(1.0 / FPS / m.opt.timestep))
    # home pose = first state of the demos: arm at zero, jaw open (read from the dataset stats if needed)
    open_deg = float(json.loads((ROOT / "datasets" / f"so101_{variant}_pick_s21" / "meta" / "episodes_stats.jsonl")  # jaw open angle, same for both shapes
                                .read_text().splitlines()[0])["stats"]["observation.state"]["max"][5])
    results, frames_out = [], []
    t0 = time.time()
    for ep in range(n):
        mujoco.mj_resetData(m, d)
        s = rng.uniform(0.8, 1.2); mass = rng.uniform(0.02, 0.06)
        half_h = set_object_size(m, og, size0, s)
        m.body_mass[obj] = mass; m.body_inertia[obj] = inertia0 * (mass / mass0) * s * s
        mujoco.mj_setConst(m, d)
        r, th = rng.uniform(0.16, 0.25), -math.pi / 2 + rng.uniform(-0.6, 0.6)
        ox, oy = r * math.cos(th), r * math.sin(th)
        d.qpos[oq:oq + 7] = [ox, oy, half_h + 0.0005, 1, 0, 0, 0]
        q0 = [0.0] * 5 + [math.radians(open_deg)]
        for i, a in enumerate(acts):
            d.qpos[qadr[i]] = q0[i]; d.ctrl[a] = q0[i]
        mujoco.mj_forward(m, d)
        policy.reset()
        vid = []
        max_z = 0.0
        dg = {"touch_moving": False, "touch_fixed": False, "touch_both_same_step": False, "touch_other_robot": False,
              "t_lift10_s": None, "max_push_mm": 0.0, "aim_at_lowest_mm": None, "aim_vs_start_mm": None}
        low_z = None
        xy0 = np.array([ox, oy])
        for t in range(STEPS):
            state = np.array([math.degrees(d.qpos[j]) for j in qadr], np.float32)
            rend.update_scene(d, camera="front"); f = rend.render().copy()
            rend.update_scene(d, camera="wrist"); w = rend.render().copy()
            if ep < n_video:
                vid.append(np.hstack([f, w]))
            to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            batch = {"observation.state": torch.from_numpy(state).unsqueeze(0),
                     "observation.images.front": to_t(f), "observation.images.wrist": to_t(w), "task": [TASK]}
            with torch.inference_mode():
                act = post(policy.select_action(pre(batch)))
            act = act.squeeze(0).float().cpu().numpy()
            for i, a in enumerate(acts):
                d.ctrl[a] = math.radians(float(act[i]))
            for _ in range(spf):
                mujoco.mj_step(m, d)
                if DIAG:
                    sides = set()
                    for b1, b2 in m.geom_bodyid[d.contact.geom[:d.ncon]] if d.ncon else []:
                        if obj in (b1, b2):
                            other = b2 if b1 == obj else b1
                            if other in side:
                                sides.add(side[other])
                    dg["touch_moving"] |= "moving" in sides; dg["touch_fixed"] |= "fixed" in sides
                    dg["touch_other_robot"] |= "robot" in sides
                    dg["touch_both_same_step"] |= {"moving", "fixed"} <= sides
                    if d.xpos[obj][2] - half_h < 0.005:   # push measured while the object is still on the table
                        dg["max_push_mm"] = max(dg["max_push_mm"], float(np.linalg.norm(d.xpos[obj][:2] - xy0)) * 1000)
            max_z = max(max_z, d.xpos[obj][2] - half_h)
            if DIAG:
                mid = d.geom_xpos[pads].mean(0)   # centre between the two finger contact pads
                if len(pads) == 2 and (low_z is None or mid[2] < low_z) and dg["t_lift10_s"] is None:
                    low_z = mid[2]   # aim error = horizontal pad-centre to object offset at the lowest point before lift
                    dg["aim_at_lowest_mm"] = round(float(np.linalg.norm(mid[:2] - d.xpos[obj][:2])) * 1000, 1)
                    dg["aim_vs_start_mm"] = round(float(np.linalg.norm(mid[:2] - xy0)) * 1000, 1)   # true aim: vs initial object position
                if dg["t_lift10_s"] is None and d.xpos[obj][2] - half_h > 0.010:
                    dg["t_lift10_s"] = round((t + 1) / FPS, 1)
        lift = float(d.xpos[obj][2] - half_h)
        ok = lift > 0.035
        results.append({"ep": ep, "obj_xy": [ox, oy], "scale": s, "mass_kg": mass,
                        "final_lift_mm": round(lift * 1000, 1), "max_lift_mm": round(max_z * 1000, 1), "success": bool(ok)})
        if DIAG:
            dg["max_push_mm"] = round(dg["max_push_mm"], 1)
            results[-1]["diag"] = dg
        if vid:
            frames_out.append((ep, ok, vid))
        print(f"ep {ep:3d} {'OK  ' if ok else 'FAIL'} lift {lift*1000:6.1f} mm  ({time.time()-t0:.0f} s)", flush=True)
    rate = sum(r["success"] for r in results) / max(1, n)
    summary = {"checkpoint": str(ckpt), "variant": variant, "scene": scene.name, "shape": SHAPE, "episodes": n, "seed": seed, "success_rate": rate,
               "steps": STEPS, "fps": FPS, "results": results}
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}))
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=1))
        if frames_out:
            import imageio.v2 as imageio
            for ep, ok, vid in frames_out:
                imageio.mimwrite(out_json.with_name(f"{out_json.stem}_ep{ep}_{'ok' if ok else 'fail'}.mp4"), vid,
                                 fps=FPS, codec="libx264", macro_block_size=16)


if __name__ == "__main__":
    main()
