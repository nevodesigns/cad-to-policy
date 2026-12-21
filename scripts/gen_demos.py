"""Generate scripted-expert pick demonstrations for the SO-101 and write a LeRobot v2.1 dataset.

The expert is the C++ IK planner (engine/plan_grasp.exe). Each episode: random object pose and size,
pre-grasp, descend, close, lift, hold. Two cameras (front, wrist) at 224x224, 10 Hz.
Only successful episodes are kept (behaviour cloning); the failure count is reported.

Usage: python gen_demos.py <variant: stock|wg2tcp> <n_episodes> <seed> [out_dir] [--preview]
Object shape: cylinder by default; set OBJ_SHAPE=box for the box task (scene variant_<variant>_box.xml).
"""
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as imageio
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
FPS = 10
IMG = 224
SHAPE = os.environ.get("OBJ_SHAPE", "cyl")   # "cyl" (default) or "box"
TASK = "pick up the red box and lift it" if SHAPE == "box" else "pick up the red cylinder and lift it"
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
# (segment, target, seconds, jaw)
SEGMENTS = [("home", "home", 0.5, "open"), ("pre", "pre", 1.2, "open"), ("descend", "grasp", 0.8, "open"),
            ("settle", "grasp", 0.2, "open"), ("close", "grasp", 0.6, "closed"), ("squeeze", "grasp", 0.3, "closed"),
            ("lift", "lift", 1.0, "closed"), ("hold", "lift", 0.5, "closed")]


def look_at_xyaxes(pos, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - np.asarray(pos, float); f /= np.linalg.norm(f)
    x = np.cross(f, up); x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return list(x) + list(y)


WRIST = {"back": 0.035, "side": 0.0, "look": 0.07}  # wrist camera offsets (m) from the TCP


def build_scene(variant, wrist=WRIST):
    """Variant scene + front and wrist cameras + red object colour. Returns (xml_path, model)."""
    src = ROOT / "sim_exports" / "lab_v1" / f"variant_{variant}_{SHAPE}.xml"
    spec = mujoco.MjSpec.from_file(str(src))
    spec.worldbody.add_camera(name="front", pos=[0.16, -0.46, 0.24],
                              xyaxes=look_at_xyaxes([0.16, -0.46, 0.24], [0.0, -0.17, 0.06]), fovy=55)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.worldbody.add_light(pos=[0.3, -0.5, 0.8], dir=[-0.3, 0.4, -0.8], diffuse=[0.6, 0.6, 0.6])
    # wrist camera: compute TCP and finger direction in the gripper frame at the open jaw
    m0 = spec.compile(); d0 = mujoco.MjData(m0)
    jaw = [i for i in range(m0.nu) if m0.actuator(i).name.endswith("___6")][0]
    d0.qpos[m0.jnt_qposadr[m0.actuator_trnid[jaw][0]]] = 1.2
    mujoco.mj_kinematics(m0, d0)
    gid = lambda suf: [g for g in range(m0.ngeom) if (m0.geom(g).name or "").endswith(suf)][0]
    fp, mp = gid("fixed_finger_pad"), gid("moving_finger_pad")
    gb = m0.geom_bodyid[fp]
    R, xg = d0.xmat[gb].reshape(3, 3), d0.xpos[gb]
    mid = 0.5 * (d0.geom_xpos[fp] + d0.geom_xpos[mp])
    dirw = d0.geom_xmat[fp].reshape(3, 3)[:, 2].copy()
    if dirw @ (mid - xg) < 0:
        dirw = -dirw
    close_w = d0.geom_xpos[mp] - d0.geom_xpos[fp]; close_w /= np.linalg.norm(close_w)
    cam_w = mid - wrist["back"] * dirw + wrist["side"] * close_w   # behind the fingers, offset to one side
    look_w = mid + wrist["look"] * dirw
    xy = look_at_xyaxes(cam_w, look_w, up=tuple(close_w))
    xl = R.T @ np.array(xy[:3]); yl = R.T @ np.array(xy[3:])
    gbody = [b for b in spec.bodies if b.name == m0.body(gb).name][0]
    gbody.add_camera(name="wrist", pos=list(R.T @ (cam_w - xg)), xyaxes=list(xl) + list(yl), fovy=75)
    for g in spec.geoms:
        if g.name == "obj_geom":
            g.rgba = [0.85, 0.12, 0.08, 1]
        if g.name.startswith("wg1_"):   # make the shoes visible to the cameras (collision unchanged)
            g.group = 2
            g.rgba = [0.95, 0.72, 0.10, 1]
    out = src.parent / f"demo_{variant}_{SHAPE}.xml"
    out.write_text(spec.to_xml(), encoding="utf-8")
    return out


def plan(scene, x, y, tcp_z):
    exe = ROOT / "engine" / "plan_grasp.exe"
    txt = subprocess.run([str(exe), str(scene), f"{x:.5f}", f"{y:.5f}", f"{tcp_z:.5f}"], capture_output=True,
                         text=True, cwd=ROOT / "engine", check=True).stdout
    p = {}
    for line in txt.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] in ("pre", "grasp", "lift"):
            p[t[0]] = [float(v) for v in t[1:6]]
        elif t[0] == "jaw":
            p["open"], p["closed"] = float(t[1]), float(t[2])
        elif t[0] == "err_mm":
            p["err_mm"] = [float(v) for v in t[1:4]]; p["tip"] = float(t[5])
    p["home"] = [0.0] * 5
    return p


def set_object_size(m, og, size0, s):
    """Scale the object geom by s; returns its half height. Cylinder size = (r, half_h), box = (hx, hy, hz)."""
    m.geom_size[og] = size0 * s
    if m.geom_type[og] == mujoco.mjtGeom.mjGEOM_BOX:
        m.geom_rbound[og] = float(np.linalg.norm(m.geom_size[og]))
        m.geom_aabb[og][3:] = m.geom_size[og]
        return float(m.geom_size[og][2])
    m.geom_rbound[og] = math.hypot(m.geom_size[og][0], m.geom_size[og][1])
    m.geom_aabb[og][3:] = [m.geom_size[og][0], m.geom_size[og][0], m.geom_size[og][1]]
    return float(m.geom_size[og][1])


def stats(arr):
    a = np.asarray(arr, dtype=np.float64)
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
            "std": a.std(0).tolist(), "count": [int(a.shape[0])]}


def img_stats(frames):
    a = np.asarray(frames, dtype=np.float64) / 255.0  # (T, H, W, 3)
    per = lambda f: np.asarray(f(a, axis=(0, 1, 2))).reshape(3, 1, 1).tolist()
    return {"min": per(np.min), "max": per(np.max), "mean": per(np.mean), "std": per(np.std), "count": [int(a.shape[0])]}


def main():
    variant, n_eps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = Path(sys.argv[4]) if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else ROOT / "datasets" / (f"so101_{variant}_box_pick_s{seed}" if SHAPE == "box" else f"so101_{variant}_pick_s{seed}")
    preview = "--preview" in sys.argv
    scene = build_scene(variant)
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
    acts = [next(i for i in range(m.nu) if m.actuator(i).name.endswith(f"___{k}")) for k in range(1, 7)]
    qadr = [m.jnt_qposadr[m.actuator_trnid[a][0]] for a in acts]
    obj = m.body("obj").id; oq = m.jnt_qposadr[m.body_jntadr[obj]]; og = m.geom("obj_geom").id
    size0, mass0, inertia0 = m.geom_size[og].copy(), float(m.body_mass[obj]), m.body_inertia[obj].copy()
    rend = mujoco.Renderer(m, IMG, IMG)
    rng = np.random.default_rng(seed)
    steps_per_frame = int(round(1.0 / FPS / m.opt.timestep))
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    for cam in ("front", "wrist"):
        (out / "videos" / "chunk-000" / f"observation.images.{cam}").mkdir(parents=True, exist_ok=True)
    episodes, ep_stats, kept, failed, gidx = [], [], 0, 0, 0
    t0 = time.time()
    attempt = 0
    while kept < n_eps and attempt < n_eps * 3:
        attempt += 1
        mujoco.mj_resetData(m, d)
        s = rng.uniform(0.8, 1.2); mass = rng.uniform(0.02, 0.06)
        half_h = set_object_size(m, og, size0, s)
        m.body_mass[obj] = mass; m.body_inertia[obj] = inertia0 * (mass / mass0) * s * s
        mujoco.mj_setConst(m, d)
        r, th = rng.uniform(0.16, 0.25), -math.pi / 2 + rng.uniform(-0.6, 0.6)
        ox, oy = r * math.cos(th), r * math.sin(th)
        d.qpos[oq:oq + 7] = [ox, oy, half_h + 0.0005, 1, 0, 0, 0]
        p = plan(scene, ox, oy, 0.05)
        tcp_z = max(half_h * 1.2, p["tip"] + 0.004)
        p = plan(scene, ox, oy, tcp_z)
        if max(p["err_mm"]) > 6:
            continue
        q = p["home"] + [p["open"]]
        for i, a in enumerate(acts):
            d.qpos[qadr[i]] = q[i]; d.ctrl[a] = q[i]
        mujoco.mj_forward(m, d)
        states, actions, fronts, wrists = [], [], [], []
        for name, key, dur, jaw in SEGMENTS:
            target = p[key] + [p[jaw]]
            n = max(1, int(round(dur * FPS)))
            start = list(q)
            for k in range(1, n + 1):
                a_ = (k / n) ** 2 * (3 - 2 * k / n)
                cmd = [s0 + (t - s0) * a_ for s0, t in zip(start, target)]
                # observation BEFORE acting (LeRobot convention: obs_t, action_t)
                states.append([math.degrees(d.qpos[j]) for j in qadr])
                actions.append([math.degrees(c) for c in cmd])
                rend.update_scene(d, camera="front"); fronts.append(rend.render().copy())
                rend.update_scene(d, camera="wrist"); wrists.append(rend.render().copy())
                for i, a in enumerate(acts):
                    d.ctrl[a] = cmd[i]
                for _ in range(steps_per_frame):
                    mujoco.mj_step(m, d)
            q = target
        lifted = d.xpos[obj][2] > half_h + 0.035
        if not lifted:
            failed += 1
            continue
        ep = kept
        L = len(states)
        table = pa.table({
            "observation.state": pa.array(np.asarray(states, np.float32).tolist(), type=pa.list_(pa.float32(), 6)),
            "action": pa.array(np.asarray(actions, np.float32).tolist(), type=pa.list_(pa.float32(), 6)),
            "timestamp": pa.array((np.arange(L) / FPS).astype(np.float32)),
            "frame_index": pa.array(np.arange(L, dtype=np.int64)),
            "episode_index": pa.array(np.full(L, ep, dtype=np.int64)),
            "index": pa.array(np.arange(gidx, gidx + L, dtype=np.int64)),
            "task_index": pa.array(np.zeros(L, dtype=np.int64)),
        })
        pq.write_table(table, out / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        for cam, frames in (("front", fronts), ("wrist", wrists)):
            imageio.mimwrite(out / "videos" / "chunk-000" / f"observation.images.{cam}" / f"episode_{ep:06d}.mp4",
                             frames, fps=FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=16)
        if preview and ep == 0:
            imageio.imwrite(out / "preview_front.png", np.hstack(fronts[::max(1, L // 6)][:6]))
            imageio.imwrite(out / "preview_wrist.png", np.hstack(wrists[::max(1, L // 6)][:6]))
        episodes.append({"episode_index": ep, "tasks": [TASK], "length": L,
                         "cad_to_policy": {"variant": variant, "obj_xy": [ox, oy], "scale": s, "mass_kg": mass}})
        ep_stats.append({"episode_index": ep, "stats": {
            "observation.state": stats(states), "action": stats(actions),
            "observation.images.front": img_stats(fronts), "observation.images.wrist": img_stats(wrists),
            "timestamp": stats(np.arange(L)[:, None] / FPS), "frame_index": stats(np.arange(L)[:, None]),
            "episode_index": stats(np.full((L, 1), ep)), "index": stats(np.arange(gidx, gidx + L)[:, None]),
            "task_index": stats(np.zeros((L, 1)))}})
        gidx += L
        kept += 1
    video_feat = lambda: {"dtype": "video", "shape": [IMG, IMG, 3], "names": ["height", "width", "channels"],
                          "info": {"video.fps": FPS, "video.height": IMG, "video.width": IMG, "video.channels": 3,
                                   "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                                   "has_audio": False}}
    names = [f"{j}.pos" for j in JOINT_NAMES]
    info = {
        "codebase_version": "v2.1", "robot_type": "so101_follower", "total_episodes": kept, "total_frames": gidx,
        "total_tasks": 1, "total_videos": 2 * kept, "total_chunks": 1, "chunks_size": 1000, "fps": FPS,
        "splits": {"train": f"0:{kept}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "action": {"dtype": "float32", "shape": [6], "names": names},
            "observation.state": {"dtype": "float32", "shape": [6], "names": names},
            "observation.images.front": video_feat(), "observation.images.wrist": video_feat(),
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (out / "meta").mkdir(exist_ok=True)
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    (out / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": TASK}) + "\n")
    (out / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (out / "meta" / "episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_stats))
    (out / "README.md").write_text(
        f"# SO-101 pick demos ({variant} fingers)\n\nScripted IK expert in local MuJoCo 4.1 on the Cyberwave SO-101 export. "
        f"Units: degrees for all 6 joints (gripper = jaw joint angle). Kept {kept} successful episodes, "
        f"{failed} failed grasps discarded, seed {seed}. Generated by scripts/gen_demos.py (CAD to Policy).\n")
    print(json.dumps({"out": str(out), "kept": kept, "failed": failed, "frames": gidx,
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
