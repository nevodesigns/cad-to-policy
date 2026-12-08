"""Test 02: export the lab environment as a MuJoCo scene (free) and unzip it."""
import json, zipfile
from cw_client import client, ROOT

state = json.loads((ROOT / "_private" / "state.json").read_text())
out_dir = ROOT / "sim_exports" / "lab_v1"
out_dir.mkdir(parents=True, exist_ok=True)
zip_path = out_dir / "scene.zip"
cw = client()
cw.environments.export_mujoco_scene(state["env"], output_path=str(zip_path), timeout=240)
with zipfile.ZipFile(zip_path) as z:
    z.extractall(out_dir)
    print("\n".join(z.namelist()[:40]))
