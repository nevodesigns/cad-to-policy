# Platform findings (Cyberwave SDK 0.7.6, 8 to 12 Dec 2026)

Reproducible issues found while building CAD to Policy. Each has a script in `scripts/` or `engine/`.

## F1. Scaled primitives keep the unscaled mass and inertia
- Steps: add the `cylinder` primitive twin, set scale (0.015, 0.015, 0.02) with `cw.twins.update(id, scale_x=..., ...)`, export with `cw.environments.export_mujoco_scene`.
- Result: collision geometry scales correctly (cylinder radius 0.015, half-height 0.02) but `<inertial mass="1.0" diaginertia="0.583333 0.583333 0.5">` is unchanged. The default primitive is a 1 m radius cylinder of 1 kg, so a 30 mm cylinder ends up with 1 kg mass and about 5,000x the correct rotational inertia.
- Effect on grasping (local MuJoCo, stock SO-101, perfect aim, 100 trials, engine/grasp_bench_v2 with GB_FILE_MASS=1):
  - real 20 g cylinder: 100% pass
  - 1 kg with correct inertia: 75% pass
  - exactly as exported (1 kg + unscaled inertia): 54% pass
- Likely related to community reports that the SO-101 cannot lift a small cube in the cloud simulation.
- Status (9 Dec): confirmed by the Cyberwave team; the catalog export scales geometry without recalculating mass or inertia. Workaround: a procedural primitive with explicit dimensions and mass (F5).

## F2. `Twin.edit_scale()` does not persist
- `obj.edit_scale(x=0.015, y=0.015, z=0.02)` returns without error, but `cw.twins.get_raw(id)` still shows scale 1.0. A direct `cw.twins.update(id, scale_x=..., scale_y=..., scale_z=...)` persists.
- Status (9 Dec): confirmed; `edit_scale()` currently calls an endpoint without scale fields. Use `cw.twins.update(...)`.

## F3. Cloud simulation joint read-back looks measured, not echoed
- In a cloud MuJoCo run, `get_joints()` returned non-exact values (shoulder 0.0088 rad when commanded 0), which suggests measured state.
- Status (9 Dec): the simulator publishes actual joint state, but the getter can also return cached commands. For measured feedback use `twin.subscribe_joints(...)` and keep only messages with `source_type="sim"`.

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
- Cloud control details (from the Cyberwave team, 9 Dec): joint commands go through actuators via `data.ctrl`, not direct `qpos` writes; position actuators have a 1.5 rad/s target rate limit; motor actuators use PD control with gravity compensation. Procedural primitives are not yet included in twin pose tracking, so the cylinder pose cannot be read live from the SDK. The root cause of the difference is still open.
- Rate limit test (9 Dec): the 1.0 s smoothstep close peaks at about 2.1 rad/s, above the 1.5 rad/s limit, so the close was slowed to 2.0 s (peak about 1.0 rad/s). Locally this still lifts 68.2 mm. In the cloud, two runs gave the same result as before.
- Measured state (9 Dec, `twin.subscribe_joints`, 548 messages with `source_type="sim"`): the arm reached the grasp pose within about 1 mrad and the measured jaw closed fully to -0.17453 rad. Locally the same pose stops the jaw on the cylinder at +0.164 rad. With command echo and timing ruled out, the gripper meets no collision at the cylinder's stored position in the cloud run: the cylinder is either elsewhere or not collidable in the cloud scene.
- Standalone repro: `scripts/cloud_vs_local_repro.py` (joint targets embedded, needs only `cyberwave` and `mujoco`).

## F7. Web fine-tune form assigns a camera role the converter rejects
- Web flow: environment -> Train -> Finetune VLA model -> existing LeRobot v2.1 dataset with cameras `observation.images.front` and `observation.images.wrist`. The form auto-assigns roles "Front" and "Wrist".
- The job (pi0.5) failed 2 s after start: `conversion_error = "Dataset conversion failed: Unknown camera roles: ['front']. Allowed: ['primary', 'secondary', 'wrist']"`. 0 credits charged.
- Workaround: create the training through the API with `metadata.camera_config = ["primary", "wrist"]` and `metadata.camera_metadata = [{"role": "primary", "column": "observation.images.front", "sensor_id": "front", "twin_uuid": ""}, {"role": "wrist", ...}]`. In the web form, pick "Primary" instead of the default "Front".
- Also: `create_mltraining` without camera roles returns a message instead of an error ("assign camera roles ... in the training form") and creates no job.
- Default pi0.5 settings seen in job metadata: LoRA r 16, max_steps 50,000, batch size 32, stop policy "iterations".

## F8. Fine-tune jobs end after 24 hours without a GPU
- Three pi0.5 fine-tune jobs created through the API (8, 9 and 11 Dec 2026) stayed in status "running" while the web app showed "Waiting for instance assignment", then each ended almost exactly 24 hours after creation: status failed, `metadata.has_error` true, `lerobot_records_count` 0, no error text, 0 credits charged.
- Job 3 used a LeRobot v3.0 dataset converted locally with LeRobot's own converter (detected as `lerobot3`, 50 of 50 episodes ingested). The platform's own lerobot3 conversion of the earlier v2.1 dataset was also downloaded and checked: 50 episodes, 2,550 frames, loads in LeRobot 0.7.1. So the dataset is not the cause; the jobs appear never to receive a GPU before a 24 hour limit.
- Side notes on the platform conversion: it stores one episode per chunk, re-encodes 224 x 224 camera video to 640 x 480, and lists `data/chunk_index` and `data/file_index` as frame features.
- Workaround used: train a small policy (ACT) locally, see [results/policy/ACT_STOCK_VS_WG2.md](results/policy/ACT_STOCK_VS_WG2.md).
