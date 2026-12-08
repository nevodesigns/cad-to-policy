# Grasp benchmark (engine/grasp_bench_v2.cpp)

C++ (MuJoCo C API) benchmark used to score finger designs. Status: working, 8 Dec 2026.

## Build (Windows, MSYS2 UCRT64 g++)
```
cd engine
g++ -O2 -std=c++17 -I../.venv/Lib/site-packages/mujoco/include grasp_bench_v2.cpp ../.venv/Lib/site-packages/mujoco/mujoco.dll -o grasp_bench_v2.exe
copy ..\.venv\Lib\site-packages\mujoco\mujoco.dll .
```

## Run
`grasp_bench_v2.exe <scene.xml> [trials] [seed] [out.csv|-] [pos_noise_mm] [yaw_noise_deg]`

Scenes come from `scripts/make_variants.py` (exported SO-101 scene + one free object + finger variant).

## Trial
1. Random object: scale 0.8 to 1.2x of a 30 mm cylinder (40 mm tall) or 30 mm box, mass 20 to 80 g, on the table 16 to 26 cm in front of the robot, yaw +-45 deg.
2. Perception noise: the planner aims at a target offset by up to `pos_noise_mm` (x, y uniform) and `yaw_noise_deg`.
3. Damped-least-squares IK (engine/so101.hpp): pre-grasp 8 cm above, fingers pointing down, wrist roll aligned to the seen yaw; descend; close; lift 7 cm.
4. Fast base swing (1 rad in 0.4 to 0.8 s) and shake (+-0.25 rad at 2.5 Hz for 0.8 s).
5. PASS = both fingers touch after closing, object lifted, still up after the swing, max slip in the gripper frame < 15 mm.

## Known limits
- Robot joints are position actuators (kp 50, force limit 3.5) as exported by Cyberwave; arm sag under load is included.
- Object size/mass randomization edits the compiled model and calls mj_setConst.
- v1 (engine/grasp_bench.cpp) is superseded: floating-object test, results invalid.
