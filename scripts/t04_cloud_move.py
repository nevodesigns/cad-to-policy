"""Test 04: start a short cloud MuJoCo run, move the SO-101, then stop (billable, kept short)."""
import json, time
from cw_client import client, ROOT

state = json.loads((ROOT / "_private" / "state.json").read_text())
cw = client(environment_id=state["env"])
env = state["env"]

sim = cw.simulations.start(env, backend="mujoco", duration=180) if hasattr(cw, "simulations") else None
if sim is None:
    cw.environments.simulations.start(env, backend="mujoco", duration=180)
mgr = cw.environments.simulations
t0 = time.time()
active = None
while time.time() - t0 < 150:
    active = mgr.get_active(env)
    print(f"{time.time()-t0:5.1f}s status:", active.status if active else None, flush=True)
    if active and active.status == "running":
        break
    time.sleep(5)

cw.affect("simulation", environment_id=env)
robot = cw.twin(twin_id=state["arm"])
print("twin:", type(robot).__name__)
poses = [(0, 0, 0, 0, 0, 30), (20, -30, 40, 20, 0, 60), (-20, -30, 40, 20, 0, 0), (0, 0, 0, 0, 0, 30)]
names = robot.joints.list()
for p in poses:
    for n, v in zip(names, p):
        robot.joints.set(n, v, degrees=True)
    print("sent pose", p, flush=True)
    time.sleep(3)
try:
    print("get_joints:", robot.get_joints() if hasattr(robot, "get_joints") else "n/a")
except Exception as e:
    print("get_joints err:", e)
active = mgr.get_active(env)
if active:
    mgr.stop(env, active.simulation_id)
    print("stopped", active.simulation_id)
