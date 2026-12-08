"""Test 01: create the lab environment and an SO-101 twin (no simulation cost)."""
import json
from cw_client import client, ROOT

ENV_NAME = "CAD to Policy Lab"
cw = client()

env = next((e for e in cw.environments.list() if e.name == ENV_NAME), None)
if env is None:
    env = cw.environments.create(name=ENV_NAME, description="CAD to Policy: SO-101 grasp tests")
    print("created env", env.uuid)
else:
    print("reusing env", env.uuid)

twins = cw.environments.get_twins(env.uuid)
arm = next((t for t in twins if "101" in (getattr(t, "name", "") or "")), None)
if arm is None:
    robot = cw.twin("the-robot-studio/so101", environment_id=env.uuid)
    print("created twin", type(robot).__name__, robot.uuid)
else:
    robot = cw.twin(twin_id=arm.uuid)
    print("reusing twin", type(robot).__name__, robot.uuid)

joints = robot.get_controllable_joint_names()
print("joints:", joints)
prims = cw.assets.list_primitives()
print("primitives:", sorted({p.registry_id_alias for p in prims if p.registry_id_alias}))
(ROOT / "_private" / "state.json").write_text(json.dumps({"env": str(env.uuid), "arm": str(robot.uuid), "joints": joints}, indent=2))
