"""Test 06: run the SAME grasp joint sequence locally (exported scene) and in the Cyberwave cloud sim.

Joint targets come from engine/plan_grasp.exe. The cloud run is short and billable.
Usage: python t06_cloud_vs_local.py [local|cloud|both]
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "sim_exports" / "lab_v3" / "mujoco_scene.xml"  # lab v2 env: SO-101 + procedural 20 g cylinder
OBJ_XY = (0.0, -0.2)
TCP_Z = 0.048
HZ = 20
# (segment name, target key, seconds)
SEQ = [("home", "home", 1.0), ("pre", "pre", 2.0), ("grasp", "grasp", 1.5), ("close", "grasp", 1.0),
       ("lift", "lift", 1.5), ("hold", "lift", 1.5)]


def plan():
    out = subprocess.run([str(ROOT / "engine" / "plan_grasp.exe"), str(SCENE), str(OBJ_XY[0]), str(OBJ_XY[1]), str(TCP_Z)],
                         capture_output=True, text=True, cwd=ROOT / "engine", check=True).stdout.split("\n")
    p = {}
    for line in out:
        t = line.split()
        if t and t[0] in ("pre", "grasp", "lift"):
            p[t[0]] = [float(v) for v in t[1:6]]
        if t and t[0] == "jaw":
            p["jaw_open"], p["jaw_closed"] = float(t[1]), float(t[2])
    p["home"] = [0, 0, 0, 0, 0]
    return p


def waypoints(p):
    """Yield (time, [6 joint radians]) at HZ, smoothstep between targets."""
    q = p["home"] + [p["jaw_open"]]
    t = 0.0
    for name, key, dur in SEQ:
        target = p[key] + [p["jaw_closed"] if name in ("close", "lift", "hold") else p["jaw_open"]]
        n = max(1, int(dur * HZ))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            t += 1.0 / HZ
            yield t, name, [a + (b - a) * s for a, b in zip(q, target)]
        q = target


def run_local(p):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    acts = [next(i for i in range(m.nu) if m.actuator(i).name.endswith(f"___{k}")) for k in range(1, 7)]
    obj = next(b for b in range(m.nbody) if m.body(b).name.startswith("procedural__"))
    jaw_q = m.jnt_qposadr[m.actuator_trnid[acts[5]][0]]
    jaw_log = {}
    z0 = d.xpos[obj][2]
    mujoco.mj_forward(m, d)
    z0 = d.xpos[obj][2]
    steps = int(round(1.0 / HZ / m.opt.timestep))
    log = {}
    for t, name, q in waypoints(p):
        d.ctrl[acts] = q
        for _ in range(steps):
            mujoco.mj_step(m, d)
        log[name] = float(d.xpos[obj][2])
        jaw_log[name] = float(d.qpos[jaw_q])
    return {"object_z_start": float(z0), "object_z_after": log, "lifted_mm": (log["hold"] - z0) * 1000,
            "jaw_rad_after": jaw_log}


def run_cloud(p):
    sys.path.insert(0, str(Path(__file__).parent))
    from cw_client import client
    state = json.loads((ROOT / "_private" / "state.json").read_text())
    cw = client(environment_id=state["env2"])
    mgr = cw.environments.simulations
    env = state["env2"]
    mgr.start(env, backend="mujoco", duration=240)
    t0 = time.time()
    while time.time() - t0 < 120:
        a = mgr.get_active(env)
        if a and a.status == "running":
            break
        time.sleep(3)
    cw.affect("simulation", environment_id=env)
    robot = cw.twin(twin_id=state["arm2"])
    names = robot.joints.list()
    # wake the controller (first command can be lost while it attaches)
    for n in names:
        robot.joints.set(n, 0.0, degrees=False)
    time.sleep(4)
    jaw_log, prev = {}, None
    wp = list(waypoints(p))
    for i, (t, name, q) in enumerate(wp):
        tick = time.time()
        for n, v in zip(names, q):
            robot.joints.set(n, v, degrees=False)
        last_of_segment = i + 1 == len(wp) or wp[i + 1][1] != name
        if last_of_segment:
            time.sleep(0.5)
            try:
                jaw_log[name] = dict(robot.get_joints())
            except Exception as e:
                jaw_log[name] = f"err {e}"
        time.sleep(max(0.0, 1.0 / HZ - (time.time() - tick)))
    a = mgr.get_active(env)
    if a:
        mgr.stop(env, a.simulation_id)
    return {"joints_after_segment": jaw_log}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "local"
    p = plan()
    print("plan:", json.dumps(p))
    if mode in ("local", "both"):
        print("LOCAL:", json.dumps(run_local(p), indent=1))
    if mode in ("cloud", "both"):
        res = run_cloud(p)
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": "cloud", "env": "lab_v2",
               "jaw_after": {k: (v.get("_6") if isinstance(v, dict) else v) for k, v in res["joints_after_segment"].items()},
               "raw": res}
        with open(ROOT / "docs" / "data" / "cloud_runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print("CLOUD jaw after:", rec["jaw_after"])
