"""Test 07: new lab env with SO-101 + a correctly specified procedural cylinder (20 g), export and verify."""
import json, zipfile
from cw_client import client, ROOT
from cyberwave.rest.models.environment_procedural_primitive_create_schema import EnvironmentProceduralPrimitiveCreateSchema

ENV_NAME = "CAD to Policy Lab v2"
cw = client()
api = cw.environments.api
state = json.loads((ROOT / "_private" / "state.json").read_text())

env = next((e for e in cw.environments.list() if e.name == ENV_NAME), None)
if env is None:
    env = cw.environments.create(name=ENV_NAME, description="CAD to Policy: cloud vs local grasp test, procedural objects")
    robot = cw.twin("the-robot-studio/so101", environment_id=env.uuid)
    print("created env", env.uuid, "arm", robot.uuid)
    state["env2"], state["arm2"] = str(env.uuid), str(robot.uuid)
    body = EnvironmentProceduralPrimitiveCreateSchema(
        template_key="cyberwave/cylinder", name="test_cylinder_20g",
        parameters={"radius": 0.015, "height": 0.04, "mass_kg": 0.02, "body_type": "dynamic",
                    "friction_static": 0.8, "friction_dynamic": 0.6},
        position={"x": 0.0, "y": -0.2, "z": 0.02})
    res = api.src_app_api_environments_create_environment_procedural_primitive(str(env.uuid), body)
    d = res.model_dump() if hasattr(res, "model_dump") else res
    print("primitive:", json.dumps(d, default=str)[:600])
    state["cyl2"] = d.get("id") or d.get("primitive_id")
    (ROOT / "_private" / "state.json").write_text(json.dumps(state, indent=2))
else:
    print("reusing env", env.uuid)

out = ROOT / "sim_exports" / "lab_v3"
out.mkdir(parents=True, exist_ok=True)
cw.environments.export_mujoco_scene(state["env2"], output_path=str(out / "scene.zip"), timeout=240)
zipfile.ZipFile(out / "scene.zip").extractall(out)
print("exported to", out)
