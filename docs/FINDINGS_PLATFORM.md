# Platform findings (Cyberwave SDK 0.7.6, 8 Dec 2026)

Reproducible issues found while building CAD to Policy. Each has a script in `scripts/` or `engine/`.

## F1. Scaled primitives keep the unscaled mass and inertia
- Steps: add the `cylinder` primitive twin, set scale (0.015, 0.015, 0.02) with `cw.twins.update(id, scale_x=..., ...)`, export with `cw.environments.export_mujoco_scene`.
- Result: collision geometry scales correctly (cylinder radius 0.015, half-height 0.02) but `<inertial mass="1.0" diaginertia="0.583333 0.583333 0.5">` is unchanged. The default primitive is a 1 m radius cylinder of 1 kg, so a 30 mm cylinder ends up with 1 kg mass and about 5,000x the correct rotational inertia.
- Effect on grasping (local MuJoCo, stock SO-101, perfect aim, 100 trials, engine/grasp_bench_v2 with GB_FILE_MASS=1):
  - real 20 g cylinder: 100% pass
  - 1 kg with correct inertia: 75% pass
  - exactly as exported (1 kg + unscaled inertia): 54% pass
- Likely related to community reports that the SO-101 cannot lift a small cube in the cloud simulation.

## F2. `Twin.edit_scale()` does not persist
- `obj.edit_scale(x=0.015, y=0.015, z=0.02)` returns without error, but `cw.twins.get_raw(id)` still shows scale 1.0. A direct `cw.twins.update(id, scale_x=..., scale_y=..., scale_z=...)` persists.

## F3. Cloud simulation joint read-back looks measured, not echoed
- In a cloud MuJoCo run, `get_joints()` returned non-exact values (shoulder 0.0088 rad when commanded 0), which suggests measured state.

## F4. SO-101 stock gripper geometry (from the export)
- Finger collision = two boxes; radial contact width 15 to 16 mm; position actuator kp 50, force limit 3.5.

## F5. Procedural primitives: create ignores a plain position dict
- `create_environment_procedural_primitive(..., position={"x":0,"y":-0.2,"z":0.02})` stored (0, 0, 0.02). Patching with `position=Position(actual_instance={...})` works.
- Procedural primitives (template `cyberwave/cylinder`) DO export correct mass and inertia (0.02 kg, 3.79e-6 / 2.25e-6 kg m^2), unlike catalog primitives (F1). Catalog primitives are also refused by the cloud MuJoCo run ("Mujoco simulation is not enabled for: Cylinder", HTTP 400).

## F6. Cloud MuJoCo drops an object that local MuJoCo holds (same scene, same commands)
- Setup: env "CAD to Policy Lab v2" (SO-101 + procedural cylinder r 15 mm, h 40 mm, 20 g, at (0, -0.2)). Joint targets from engine/plan_grasp.exe; identical 20 Hz smoothstep sequence home, pre-grasp, descend, close, lift 7 cm, hold (scripts/t06_cloud_vs_local.py).
- Local (exported scene, MuJoCo 4.1): jaw after close +0.163 rad (on object), after lift +0.167 rad, object lifted 68 mm.
- Cloud (8 Dec 2026, one run): jaw after close +0.213 rad (on object), after lift **-0.1745 rad** (fully closed = object lost).
- Repeats (8 Dec 15:55 and 15:56): the arm reached the planned grasp pose within 0.003 rad, but the jaw closed fully at the grasp (-0.1745 rad), i.e. no contact with the cylinder. The stored cylinder pose was unchanged (0, -0.2, 0.02) per a fresh export.
- Summary: cloud 0 of 3 lifts (1 run: contact then lost on lift; 2 runs: no contact at all), local 1 of 1 deterministic lift with the same commands. The cloud behaviour is inconsistent run to run; the cause is not isolated (no access to the cloud object pose from the SDK). Next: add a camera view or ask the team for a way to read sim object poses.

## F7. Web fine-tune form assigns a camera role the converter rejects
- Web flow: environment -> Train -> Finetune VLA model -> existing LeRobot v2.1 dataset with cameras `observation.images.front` and `observation.images.wrist`. The form auto-assigns roles "Front" and "Wrist".
- The job (pi0.5) failed 2 s after start: `conversion_error = "Dataset conversion failed: Unknown camera roles: ['front']. Allowed: ['primary', 'secondary', 'wrist']"`. 0 credits charged.
- Workaround: create the training through the API with `metadata.camera_config = ["primary", "wrist"]` and `metadata.camera_metadata = [{"role": "primary", "column": "observation.images.front", "sensor_id": "front", "twin_uuid": ""}, {"role": "wrist", ...}]`. In the web form, pick "Primary" instead of the default "Front".
- Also: `create_mltraining` without camera roles returns a message instead of an error ("assign camera roles ... in the training form") and creates no job.
- Default pi0.5 settings seen in job metadata: LoRA r 16, max_steps 50,000, batch size 32, stop policy "iterations".
