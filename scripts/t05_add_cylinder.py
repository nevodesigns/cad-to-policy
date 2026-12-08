"""Test 05: add a cylinder primitive twin to the lab env, export to MuJoCo, inspect how it is modelled."""
import json, zipfile
from cw_client import client, ROOT

state = json.loads((ROOT / "_private" / "state.json").read_text())
cw = client()
env = state["env"]
twins = cw.environments.get_twins(env)
cyl = next((t for t in twins if "ylinder" in (t.name or "")), None)
if cyl is None:
    obj = cw.twin("cylinder", environment_id=env)
    obj.edit_position(x=0.0, y=-0.20, z=0.02)
    print("created cylinder twin", obj.uuid)
    state["cyl"] = str(obj.uuid)
else:
    state["cyl"] = str(cyl.uuid)
    print("reusing cylinder twin", cyl.uuid)
(ROOT / "_private" / "state.json").write_text(json.dumps(state, indent=2))
out = ROOT / "sim_exports" / "lab_v2"
out.mkdir(parents=True, exist_ok=True)
cw.environments.export_mujoco_scene(env, output_path=str(out / "scene.zip"), timeout=240)
zipfile.ZipFile(out / "scene.zip").extractall(out)
print("exported")
