# CAD to Policy

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25719036.svg)](https://doi.org/10.5281/zenodo.25719036)

**Designing robot fingers that forgive imprecise AI.** A Cyberwave Builders Program (Cohort 3, Simulation Track) project by Nwokolo Victor Oluebubechukwu (NEVO DESIGNS).

Learned robot policies, such as vision-language-action (VLA) models, place a gripper with centimetre-level error. This project asks a mechanical engineering question about that: instead of only training a better policy, can we design hardware that tolerates the error, and measure how much it helps?

**Get the files.** Print the shoes: [Printables](https://www.printables.com/model/1984353-wg2-bolt-on-finger-shoes-for-the-so-101-robot-arm). Datasets (1,000 demos each, LeRobot format): [WG2 cylinder](https://huggingface.co/datasets/NEVODESIGN/so101-wg2-cylinder-pick-1000), [stock cylinder](https://huggingface.co/datasets/NEVODESIGN/so101-stock-cylinder-pick-1000), [WG2 box](https://huggingface.co/datasets/NEVODESIGN/so101-wg2-box-pick-1000), [stock box](https://huggingface.co/datasets/NEVODESIGN/so101-stock-box-pick-1000). Trained policies: [ACT](https://huggingface.co/NEVODESIGN/act-so101-cylinder-stock-vs-wg2), [Diffusion Policy](https://huggingface.co/NEVODESIGN/diffusion-so101-cylinder-stock-vs-wg2). Cite: [doi.org/10.5281/zenodo.25719036](https://doi.org/10.5281/zenodo.25719036).

![Same pick, same aiming error: stock fingers miss, WG2 shoes hold](media/sim/trial9/side_by_side_3_lift.png)

![Pick success vs aiming error](media/charts/success_vs_aim_error.png)

## Demo video

[![Watch the CAD to Policy demo (2 min 20 s)](media/video/demo_final_thumbnail.jpg)](media/video/cad_to_policy_demo_final.mp4)

Evidence poster (design, benchmark, policy results, failure analysis, robustness checks): [media/charts/evidence_poster.png](media/charts/evidence_poster.png)

77 seconds: the problem, the WG2 shoes in CAD, side-by-side cylinder and box picks in simulation, and the results. Click the image to play.

## Results at a glance

Table-top pick with the SO-101 arm in MuJoCo: random object size (0.8 to 1.2x) and mass (20 to 80 g), deliberate aiming error, then lift, fast swing and shake. 300 randomized trials per cell.

| Aiming error | Stock fingers, cylinder | WG2 shoes, cylinder | Stock fingers, box | WG2 shoes, box |
|---|---|---|---|---|
| 0 mm | 99.7% | 99.3% | 100% | 100% |
| 10 mm | 74.6% | 98.7% | 99.7% | 100% |
| 15 mm | 50.5% | **97.6%** | 89.5% | **99.7%** |
| 20 mm | 34.4% | **84.3%** | 76.4% | **96.6%** |
| 25 mm | 27.6% | 71.5% | 64.2% | 87.5% |

In this table both grippers use box-shaped contact geometry: the stock pads as defined in the exported SO-101 model, and the WG2 shoes as plate and sleeve boxes measured from the SolidWorks parts.

**Cross-check with the exact SolidWorks geometry.** Rerun with the WG2 shoes exported from SolidWorks and used directly for collision, WG2 still beats stock at every aiming error (cylinders at 15 mm: 27.8% stock vs 87.1% WG2, with both grippers on MuJoCo's mesh contact routine). Absolute numbers shift with the contact routine; the comparison holds. Details: [docs/BENCHMARK.md](docs/BENCHMARK.md#geometry-cross-check-solidworks-shoe-geometry-vs-box-approximation-9-dec-2026).

**Learned policy.** Policies trained from camera images on 1,000 WG2 demonstrations pick the cylinder in **82.8%** of 100 unseen placements, against **48.0%** for the same setup trained on stock-finger demonstrations (mean of 5 training seeds; WG2 higher in every seed; 95% CI of the gain +24 to +45 points). Both policies aim about equally well, about 13 mm beyond a perfect grasp; with the same aiming error, the WG2 shoes still hold the object. The gain holds when the same policies are re-tested with the exact SolidWorks shoe geometry (76.8% vs 40.6%, 5 of 5 seeds). On a box the gain is smaller: 83.8% vs 68.8% with 1,000 demos (5 of 5 seeds, validation-selected checkpoints; see the results file for last-checkpoint numbers). Across four studies WG2 is higher in 19 of 20 seed pairs. A second policy family, Diffusion Policy (3 seeds), learns to aim precisely enough that both grippers reach 99 to 100% once fully trained; there WG2's benefit shows as faster learning (85.0% vs 65.8% mean validation success over training, 3 of 3 seeds). The fingertips help most when the policy's aim is imperfect. Details: [docs/results/policy/ACT_STOCK_VS_WG2.md](docs/results/policy/ACT_STOCK_VS_WG2.md).

[![Trained policies on the same placement: stock fingers miss, WG2 shoes lift](media/video/act_1000demos_seed4_stock_vs_wg2_still.png)](media/video/act_1000demos_seed4_stock_vs_wg2.mp4)

Status: gripper design **verified in simulation**, including with the exact SolidWorks geometry; learned-policy gain **measured in simulation** over 5 training seeds, two data sizes, two object shapes and two contact models, and checked with a second policy family.

## How it works

1. **Diagnose.** A C++ benchmark on the MuJoCo C API runs hundreds of randomized pick trials with a damped least squares IK planner. It showed the stock SO-101 fails mostly on aiming error toward or away from the robot: the finger pads are only 15 to 16 mm wide in that direction and the jaw closes like a pincer, so an off-centre object is squeezed out. Raising pad friction, even from 0.6 to 2.0 with torsional and rolling friction, changed success at 15 mm by at most about 4 points ([friction baseline](docs/BENCHMARK.md#friction-and-soft-pad-baseline-can-grippier-stock-pads-close-the-gap-28-dec-2026)).
2. **Design.** Bolt-on shoes for both fingers, modelled in SolidWorks 2025 with a native feature tree:
   - internal pocket as a lofted cut through measured cross-sections of the real finger (0.3 mm clearance, lead-in at the mouth), so the shoe slides on and wedges in place
   - flat 38 mm contact face (the width study showed gains level off past 32 to 40 mm)
   - 1.5 mm recess for a TPU grip pad, M3 set-screw pilot, engraved branding
   - 25.0 g (jaw) and 18.0 g (fixed) in PLA
   ![WG2 shoes fitted on the SO-101 gripper](media/cad/gripper_wg2_trimetric_hd.png)
3. **Verify.** Each candidate is scored by the same benchmark before any CAD time is spent. Ideas that lost were dropped on evidence: friction tuning alone gained only 2 to 4 points, and a self-centring V-groove underperformed a simple flat face. Shoes also ship with a recalibrated tool centre point, which fixed misses on the largest boxes.
4. **Learn.** A scripted expert generates 300 and then 1,000 demonstrations with each gripper (front and wrist cameras, LeRobot format). An ACT policy is trained on each set with identical settings and tested closed loop on the same unseen placements, so any difference comes from the fingertips. The same datasets are uploaded to Cyberwave for a pi0.5 fine-tune.

## Integration with the SO-101

The shoes change only the fingertips. Servos, wiring, firmware and the arm's kinematic chain are untouched.

- **Mechanical.** Each shoe slides over the stock finger. Its pocket follows the finger's measured cross-sections with 0.3 mm clearance, so it wedges in place, and an M3 set screw locks it. The jaw shoe rides on the moving jaw driven by the gripper servo; the fixed shoe sits on the static finger. Removing the screw returns the gripper to stock.
- **Kinematic.** The grasp point moves to the shoe contact faces, so the planner uses a recalibrated tool centre point for WG2. Joint limits and the gripper's open and closed positions are the same as stock.
- **Simulation.** In the MuJoCo scene exported from the Cyberwave environment, each shoe is added as a child body welded to its finger, with collision geometry and mass taken from the CAD. The gripper actuator and its gains are unchanged, so stock and WG2 runs differ only in fingertip geometry and mass.
- **Policy.** The action space is identical (6 joint targets), so the same policy setup is trained on stock and WG2 demonstrations.

## Repository layout

| Path | Contents |
|---|---|
| `engine/` | C++ engine: `grasp_bench_v2.cpp` (benchmark), `cup_bench.cpp` (paper cup pick with grip control), `so101.hpp` (model lookups, TCP, IK), `plan_grasp.cpp` (grasp planner CLI), `grasp_bench.cpp` (v1, superseded) |
| `scripts/` | Python tools: scene variants, demo generator, dataset validator, renders, policy training and evaluation (`run_local_pipeline.sh`, `run_policy_pipeline.sh`, `ckpt_select_runs.sh`, `eval_policy.py`, `expert_diag.py`, `policy_side_by_side.py`), Cyberwave tests (`t01` to `t10`), cloud vs local repro |
| `cad/` | SolidWorks parts `WG2_jaw_shoe.SLDPRT`, `WG2_fixed_shoe.SLDPRT`, their STL exports (used for the exact-geometry collision check) and previews; `cup1/` pivot pads and clevis shoes; `paper_cup/` reference cup |
| `docs/` | Benchmark specification, paper cup study (`CUP_GRIP.md`), result tables (`results/`) and platform findings |
| `media/` | Results chart, simulation renders and video, demo video, CAD images, platform screenshots |

## Quick start

Requirements: Windows or Linux, Python 3.12+, a C++17 compiler (tested with MSYS2 UCRT64 g++ 15.2).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux: .venv/bin/python

# Cyberwave API token (only for the cloud steps)
echo CYBERWAVE_API_KEY=your_token > .env

# 1. Lab environment with an SO-101 twin, then export it to MuJoCo
.venv/Scripts/python scripts/t01_setup_env.py
.venv/Scripts/python scripts/t02_export_mujoco.py

# 2. Build the finger variants (stock, width study, V-groove, WG2 ...)
.venv/Scripts/python scripts/make_variants.py

# 3. Build and run the benchmark (MuJoCo headers and library ship with the mujoco wheel)
cd engine
g++ -O2 -std=c++17 -I../.venv/Lib/site-packages/mujoco/include grasp_bench_v2.cpp ../.venv/Lib/site-packages/mujoco/mujoco.dll -o grasp_bench_v2.exe
g++ -O2 -std=c++17 -I../.venv/Lib/site-packages/mujoco/include plan_grasp.cpp ../.venv/Lib/site-packages/mujoco/mujoco.dll -o plan_grasp.exe
cp ../.venv/Lib/site-packages/mujoco/mujoco.dll .
./grasp_bench_v2.exe ../sim_exports/lab_v1/variant_wg2tcp_cyl.xml 300 13 - 15 10
cd ..

# 4. Generate and validate demonstrations (LeRobot v2.1)
.venv/Scripts/python scripts/gen_demos.py wg2tcp 50 7
.venv/Scripts/python scripts/validate_lerobot.py datasets/so101_wg2tcp_pick_s7
```

Benchmark usage and pass rules: [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Paper cup study: pivot pads and slip-adaptive grip

A soft, light object is a harder test than a cylinder: flat finger faces meet a 50 mm cup at about 60 degrees and dent it. Self-aligning pivot pads designed in SolidWorks, plus a slip-adaptive grip that starts gentle and only squeezes harder when the cup slips, picked the cup without crushing it in 92.5% of trials when centred and 62% with up to 10 mm aiming error. The stock fingers crushed every cup they held. Simulation only, with an assumed cup stiffness; details, limits and reproduce steps in [docs/CUP_GRIP.md](docs/CUP_GRIP.md).

[![Stock fingers vs pivot pads on a paper cup](media/sim/cup_v4/side_by_side_5_end.png)](media/video/cup_v4_stock_vs_pivot_pads.mp4)

## Platform findings

While building, I documented reproducible issues in the Cyberwave platform and shared them with the team, including scaled catalog primitives that keep their original 1 kg mass and inertia (halving grasp success on their own), a grasp that holds in local MuJoCo but not in the cloud simulation, and a fine-tune form whose default camera role is rejected by the converter. Details and workarounds: [docs/FINDINGS_PLATFORM.md](docs/FINDINGS_PLATFORM.md).

## Roadmap

- [x] C++ grasp benchmark and IK planner
- [x] Failure diagnosis and width / V-groove studies
- [x] WG2 shoes in SolidWorks, verified in simulation
- [x] Paper cup study: SolidWorks pivot pads and slip-adaptive grip control (simulation)
- [ ] Real SO-101 validation: print the shoes, 20 + 20 paired grasps against the simulation prediction
- [x] Demonstration generator and dataset upload to Cyberwave
- [x] Learned policy (ACT) trained on stock vs WG2 demonstrations: 48.0% vs 82.8% on unseen placements (5 seeds, 1,000 demos)
- [x] Five training seeds, two data sizes and two shapes, with contact-level failure analysis, a scripted-expert baseline and an exact-geometry contact check
- [x] Second policy family (Diffusion Policy, 3 seeds): both grippers reach a ceiling when fully trained; WG2 learns faster
- [ ] pi0.5 fine-tune on Cyberwave (three jobs ended without a GPU assignment; followed up with the team)
- [ ] SO-101 + WG2 as a custom Cyberwave asset
- [x] Demo video, final cut ([media/video/cad_to_policy_demo_final.mp4](media/video/cad_to_policy_demo_final.mp4)); first cut kept at media/video/cad_to_policy_demo.mp4

## Acknowledgements

Built on [Cyberwave](https://cyberwave.com), [MuJoCo](https://mujoco.org), [LeRobot](https://github.com/huggingface/lerobot) and the open-source SO-101 arm by The Robot Studio.

## License

Released under the [MIT License](LICENSE): code, CAD files, data and media in this repository are free to use, modify and share, with attribution. The SO-101 arm design belongs to The Robot Studio and is covered by its own open-source license.
