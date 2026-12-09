"""Cloud vs local grasp repro: SO-101 picks a 20 g procedural cylinder.

Sends the SAME 20 Hz joint sequence (home, pre-grasp, descend, close, lift 7 cm, hold)
to the exported MuJoCo scene locally and to the Cyberwave cloud MuJoCo simulation,
then prints the gripper joint (_6) after each segment.

Expected: the jaw stops on the cylinder (about +0.16 to +0.21 rad) after "close" and stays
there through "lift" and "hold". Fully closed (-0.1745 rad) means no contact or object lost.

Requirements: pip install cyberwave==0.7.6 mujoco==4.1.0 numpy
Usage:
  python cloud_vs_local_repro.py local <path/to/mujoco_scene.xml>
  python cloud_vs_local_repro.py cloud <environment_uuid> <so101_twin_uuid>
Optional: set CLOSE_SECONDS (default 1.0) to slow the jaw close, e.g. 2.0 keeps the
jaw under the cloud position actuators' 1.5 rad/s target rate limit.
Cloud mode reads the API key from the CYBERWAVE_API_KEY environment variable.
"""
import os, sys, time

HZ = 20
# Joint targets in radians for joints _1.._5, solved by IK for a cylinder at (0, -0.2) on the table.
TARGETS = {
    "home":  [0.0, 0.0, 0.0, 0.0, 0.0],
    "pre":   [0.13550, -0.35706, 0.51071, 1.41531, 0.12541],
    "grasp": [0.13552, -0.03540, 0.83810, 0.76923, 0.12553],
    "lift":  [0.13553, -0.34101, 0.57075, 1.34089, 0.12560],
}
JAW_OPEN, JAW_CLOSED = 1.2, -0.17453
# (segment, target, seconds); the jaw closes from "close" onward
CLOSE_S = float(os.environ.get("CLOSE_SECONDS", "1.0"))
SEQ = [("home", "home", 1.0), ("pre", "pre", 2.0), ("grasp", "grasp", 1.5), ("close", "grasp", CLOSE_S),
       ("lift", "lift", 1.5), ("hold", "lift", 1.5)]


def waypoints():
    """Yield (segment, [6 joint radians]) at HZ with smoothstep interpolation."""
    q = TARGETS["home"] + [JAW_OPEN]
    for name, key, dur in SEQ:
        target = TARGETS[key] + [JAW_CLOSED if name in ("close", "lift", "hold") else JAW_OPEN]
        n = max(1, int(dur * HZ))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            yield name, [a + (b - a) * s for a, b in zip(q, target)]
        q = target


def run_local(scene):
    import mujoco
    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    acts = [next(i for i in range(m.nu) if m.actuator(i).name.endswith(f"___{k}")) for k in range(1, 7)]
    obj = next(b for b in range(m.nbody) if m.body(b).name.startswith("procedural__"))
    jaw_q = m.jnt_qposadr[m.actuator_trnid[acts[5]][0]]
    mujoco.mj_forward(m, d)
    z0 = d.xpos[obj][2]
    steps = int(round(1.0 / HZ / m.opt.timestep))
    wp = list(waypoints())
    for i, (name, q) in enumerate(wp):
        d.ctrl[acts] = q
        for _ in range(steps):
            mujoco.mj_step(m, d)
        if i + 1 == len(wp) or wp[i + 1][0] != name:
            print(f"{name:6s} jaw {d.qpos[jaw_q]:+.4f} rad  object z {d.xpos[obj][2] * 1000:6.1f} mm")
    print(f"object lifted {(d.xpos[obj][2] - z0) * 1000:.1f} mm")


def run_cloud(env_id, twin_id):
    from cyberwave import Cyberwave
    cw = Cyberwave(api_key=os.environ["CYBERWAVE_API_KEY"], environment_id=env_id)
    sims = cw.environments.simulations
    sims.start(env_id, backend="mujoco", duration=240)
    t0 = time.time()
    while time.time() - t0 < 120:
        a = sims.get_active(env_id)
        if a and a.status == "running":
            break
        time.sleep(3)
    cw.affect("simulation", environment_id=env_id)
    robot = cw.twin(twin_id=twin_id)
    names = robot.joints.list()
    # measured joint state from the simulator (source_type == "sim"); get_joints() can return cached commands
    sim_msgs, other_types = [], set()

    def on_joints(msg):
        st = msg.get("source_type") if isinstance(msg, dict) else None
        if st == "sim":
            sim_msgs.append(msg)
        else:
            other_types.add(str(st))

    robot.subscribe_joints(on_joints)
    for n in names:  # first command can be lost while the controller attaches
        robot.joints.set(n, 0.0, degrees=False)
    time.sleep(4)
    wp = list(waypoints())
    try:
        for i, (name, q) in enumerate(wp):
            tick = time.time()
            for n, v in zip(names, q):
                robot.joints.set(n, v, degrees=False)
            if i + 1 == len(wp) or wp[i + 1][0] != name:
                time.sleep(0.5)
                j = dict(robot.get_joints())
                meas = sim_msgs[-1] if sim_msgs else None
                print(f"{name:6s} get_joints jaw {j.get(names[5]):+.4f} rad  arm {[round(j.get(n), 3) for n in names[:5]]}"
                      f"  | sim msgs {len(sim_msgs)} last: {str(meas)[:300]}")
            time.sleep(max(0.0, 1.0 / HZ - (time.time() - tick)))
    finally:
        print("non-sim source types seen:", sorted(other_types))
        a = sims.get_active(env_id)
        if a:
            sims.stop(env_id, a.simulation_id)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "local":
        run_local(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "cloud":
        run_cloud(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
