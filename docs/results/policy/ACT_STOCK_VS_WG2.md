# Learned policy: stock fingers vs WG2 shoes (ACT, local training)

Question: does the WG2 hardware gain from the scripted benchmark carry over to a learned policy that sees only cameras and joint angles?

## Setup

| Item | Value |
|---|---|
| Policy | ACT (LeRobot 0.7.1), 52 M parameters, action chunk 20, executes 5 steps per inference, batch 8, 20,000 steps |
| Training data | 300 scripted-expert demonstrations per gripper (`datasets/so101_{stock,wg2tcp}_pick_s21`, seed 21), converted to LeRobot v3.0 with LeRobot's own converter |
| Observations | joint state (6, degrees), front camera and wrist camera at 224 x 224 |
| Actions | 6 joint targets (degrees) at 10 Hz |
| Hardware | one NVIDIA Quadro T1000 (4 GB), about 2 hours per run |
| Evaluation | `scripts/eval_policy.py`: closed loop in MuJoCo, 70 control steps (7 s), success = cylinder lifted more than 35 mm |
| Test set | 100 placements the policies never saw (seed 2026): radius 0.16 to 0.25 m, bearing within 0.6 rad of straight ahead, scale 0.8 to 1.2x, mass 20 to 60 g. Identical placements for both policies. |

The only difference between the two runs is the fingertip geometry in the demonstrations and in the test scene. Training settings, seeds and test placements are the same.

Check of the test itself: replaying the recorded expert actions in the test scene lifts the cylinder in 20 of 20 episodes for both grippers.

## Results: 5 training seeds, two data sizes

Two studies with identical settings apart from data size and training length:

| Study | Demos per gripper | Training steps | Seeds |
|---|---|---|---|
| A | 300 (seed 21) | 20,000 | 1 to 5 |
| B | 1,000 (seed 31) | 40,000 | 1 to 5 |

Every 5,000-step checkpoint is scored on 50 validation placements (seed 777). The best one per run is then scored once on the 100 test placements (seed 2026). The test set is never used to choose a checkpoint. The last checkpoint of every run is also reported.

### Study B (1,000 demos), test success (%)

| Seed | Stock, best (step) | WG2, best (step) | Difference | Stock, last | WG2, last |
|---|---|---|---|---|---|
| 1 | 33 (20k) | 76 (30k) | +43 | 3 | 17 |
| 2 | 64 (40k) | 89 (35k) | +25 | 64 | 70 |
| 3 | 47 (35k) | 83 (35k) | +36 | 10 | 60 |
| 4 | 38 (40k) | 83 (35k) | +45 | 38 | 86 |
| 5 | 58 (40k) | 83 (35k) | +25 | 58 | 11 |
| **Mean** | **48.0** | **82.8** | **+34.8** | 34.6 | 48.8 |

Best checkpoints: WG2 higher in 5 of 5 seeds; seed-level paired t = 8.15 (df 4, p = 0.0012); hierarchical bootstrap (seeds, then placements) 95% CI of the difference [+24.2, +45.4] points.
Last checkpoints: WG2 higher in 4 of 5 seeds, mean +14.2, not significant (p = 0.47). Several runs collapse late in training (validation drops to 10 to 26% at 40k on some seeds), so checkpoint selection on held-out validation placements is part of the method.

### Study A (300 demos), test success (%)

| Seed | Stock, best | WG2, best | Difference | Stock, last (20k) | WG2, last (20k) |
|---|---|---|---|---|---|
| 1 | 28 | 63 | +35 | 26 | 63 |
| 2 | 53 | 77 | +24 | 53 | 57 |
| 3 | 33 | 53 | +20 | 8 | 32 |
| 4 | 52 | 78 | +26 | 52 | 55 |
| 5 | 58 | 83 | +25 | 58 | 53 |
| **Mean** | **44.8** | **70.8** | **+26.0** | 39.4 | 52.0 |

Best checkpoints: WG2 higher in 5 of 5 seeds; t = 10.53 (p = 0.0005); 95% CI [+17.2, +35.2]. Last checkpoints: +12.6, p = 0.18.

More data helped the WG2 policies (+12.0 points) far more than the stock policies (+3.2 points).

### Why the stock policies fail

Each test episode was replayed with contact logging (same checkpoints, same placements, on CPU; CPU and GPU agree within 4 episodes per run). Study B, 500 episodes per gripper:

| Outcome | Stock | WG2 |
|---|---|---|
| Lifted | 48.2% | 82.0% |
| No finger touched the object | 6.6% | 2.6% |
| Only one finger touched it (knocked away) | 30.2% | 6.6% |
| Both fingers touched, not held | 12.8% | 7.8% |
| Other | 2.2% | 1.0% |

From study A to study B, extra data cut the stock policies' clean misses (16.6% to 6.6%) but not the one-finger knocks (27.4% to 30.2%). That failure comes from the finger geometry, and WG2 removes most of it.

### Same aiming error, different outcome

The scripted expert that generated the demonstrations was run on the same 100 test placements (`scripts/expert_diag.py`). Even its perfectly aimed grasps move the object about 21 mm while the jaw closes. So each policy's aim error is measured as the extra offset beyond the expert's on the same placement (finger-pad midpoint at the lowest point before lift, relative to the object's start position).

| Extra aim error | Stock | WG2 |
|---|---|---|
| Median | 13.3 mm | 12.9 mm |
| Success, under 5 mm | 71% | 95% |
| Success, 5 to 10 mm | 71% | 91% |
| Success, 10 to 20 mm | 39% | 81% |
| Success, over 20 mm | 26% | 72% |

Both policies aim equally well; the WG2 shoes turn far more of the same near misses into holds.

![Study B: pick success per seed and by aiming error](../../../media/charts/act_policy_5seeds_1000demos.png)

Video, study B seed 4, four test placements (three where stock misses and WG2 lifts, one where both lift): [media/video/act_1000demos_seed4_stock_vs_wg2.mp4](../../../media/video/act_1000demos_seed4_stock_vs_wg2.mp4)

### Box (300 demos, 20k steps, 5 seeds)

The same study A setup with a box instead of a cylinder. Test success (%), 100 unseen placements:

| Seed | Stock, best | WG2, best | Difference | Stock, last (20k) | WG2, last (20k) |
|---|---|---|---|---|---|
| 1 | 47 | 84 | +37 | 56 | 85 |
| 2 | 65 | 91 | +26 | 56 | 60 |
| 3 | 46 | 44 | -2 | 54 | 54 |
| 4 | 71 | 79 | +8 | 54 | 60 |
| 5 | 75 | 88 | +13 | 74 | 69 |
| **Mean** | **60.8** | **77.2** | **+16.4** | 58.8 | 65.6 |

WG2 higher in 4 of 5 seeds; hierarchical bootstrap 95% CI of the difference [+2.4, +30.2] points; seed-level paired t = 2.40 (df 4, p = 0.075). The gain is smaller and less certain than on the cylinder: the stock fingers already grip the flat box faces better (60.8% vs 44.8% on the cylinder), so there is less to fix. The failure pattern is the same: one-finger knocks in 25.8% of stock episodes vs 14.0% for WG2. 
Video, box seed 2, five test placements (three where only WG2 lifts, one where both lift, one where only stock lifts): [media/video/act_box_seed2_stock_vs_wg2.mp4](../../../media/video/act_box_seed2_stock_vs_wg2.mp4). Replays can differ from the scored test run on borderline placements (small numerical differences); each clip is labelled with what happened in the replay.

![Mean test success in every study](../../../media/charts/act_summary_all_studies.png)

![How each test episode ended](../../../media/charts/act_failure_classes_all_studies.png)

![Validation success at every checkpoint](../../../media/charts/act_validation_curves_all_studies.png)

### Box (1,000 demos, 40k steps, 5 seeds)

The study B setup with the box. Test success (%), 100 unseen placements:

| Seed | Stock, best (step) | WG2, best (step) | Difference | Stock, last (40k) | WG2, last (40k) |
|---|---|---|---|---|---|
| 1 | 54 (25k) | 84 (30k) | +30 | 33 | 72 |
| 2 | 81 (25k) | 85 (35k) | +4 | 80 | 5 |
| 3 | 60 (25k) | 81 (35k) | +21 | 62 | 71 |
| 4 | 66 (25k) | 83 (35k) | +17 | 57 | 55 |
| 5 | 83 (40k) | 86 (10k) | +3 | 83 | 29 |
| **Mean** | **68.8** | **83.8** | **+15.0** | 63.0 | 46.4 |

Best checkpoints: WG2 higher in 5 of 5 seeds; t = 2.91 (df 4, p = 0.044); hierarchical bootstrap 95% CI [+3.6, +26.2] points.
Last checkpoints: WG2 is lower (46.4 vs 63.0). Several WG2 box runs collapse late in training (seed 2 falls to 5% at 40k); their validation success had already dropped after 30k to 35k, which is why the selection protocol picks an earlier checkpoint. We report both columns: with validation-based selection, which is part of the method and never looks at the test set, WG2 wins every seed; trained blindly to a fixed step count, the box result would not hold. Across the four studies WG2 is higher in 19 of 20 best-checkpoint seed pairs.

### Contact-model check: exact SolidWorks geometry

All 20 validation-selected cylinder policies were re-tested on the same 100 test placements in scenes that look identical to the training scenes (first frames match to within 1 of 255 per pixel) but collide through MuJoCo's mesh routine: stock pads as box-shaped meshes and WG2 as the exact SolidWorks shoes split into plate and sleeve (`scripts/make_mesh_eval_scenes.py`, `eval_policy.py` with `EVAL_SCENE`). The scripted expert lifts the cylinder in 100 of 100 placements in both mesh scenes.

| Study | Contacts | WG2 | Stock | Gain | Seeds WG2 higher |
|---|---|---|---|---|---|
| Cylinder, 300 demos | box primitives (training) | 70.8 | 44.8 | +26.0 | 5/5 |
| Cylinder, 300 demos | meshes, exact SolidWorks WG2 | 64.2 | 39.4 | +24.8 | 5/5 |
| Cylinder, 1,000 demos | box primitives (training) | 82.8 | 48.0 | +34.8 | 5/5 |
| Cylinder, 1,000 demos | meshes, exact SolidWorks WG2 | 76.8 | 40.6 | +36.2 | 5/5 |

Both grippers lose a few points under mesh contacts, but the gain is unchanged: the policy result does not depend on the simplified contact model.

![Contact-model check](../../../media/charts/act_a2_contact_model_check.png)

### Second policy family: Diffusion Policy (1,000 cylinder demos, 3 seeds)

To check that the result is not specific to ACT, a Diffusion Policy (LeRobot 0.7.1: horizon 16, 8 action steps, 208 px crop, U-Net 256/512/1024, DDIM with 10 inference steps) was trained on the same 1,000-demo cylinder sets, 3 training seeds per gripper, 40k steps, with the same selection protocol (every 5k checkpoint on the 50 validation placements, the best on the 100 test placements, plus the final checkpoint).

| Gripper | Test success, selected = final 40k (%) | Mean validation success over training (%) | Steps to first validation >= 95% |
|---|---|---|---|
| WG2, seeds 1/2/3 | 100 / 100 / 100 (mean 100.0) | 85.5 / 83.8 / 85.8 (mean 85.0) | 25k / 20k / 25k |
| Stock, seeds 1/2/3 | 100 / 100 / 99 (mean 99.7) | 64.5 / 61.5 / 71.5 (mean 65.8) | 30k / 35k / 30k |

Fully trained, Diffusion Policy aims precisely enough that both grippers succeed on almost every unseen placement: **no final-performance gain for WG2 with this policy**. The gripper effect shows in learning speed instead: WG2 is ahead over training in 3 of 3 seed pairs (+19.2 points mean validation success, paired t = 7.7, df 2, p about 0.016) and reaches 95% validation success about a quarter sooner. Together with the ACT results and the aiming-error curve below, this supports one reading: forgiving fingertips help in proportion to the policy's aiming error. They matter most for an imprecise or partly trained policy and least for a converged precise one. Only 3 seeds per gripper and one object, so treat the p value as indicative.

![Diffusion Policy validation curves](../../../media/charts/dp_validation_curves.png)

### Scripted benchmark: success vs aiming error

![Grasp success vs aiming error, both contact models, both shapes](../../../media/charts/act_dose_response_aim_error.png)

Data: docs/BENCHMARK.md and the README table, 300 trials per point, shaded bands are Wilson 95% intervals.

### First result (study A, seed 1)

The first run (seed 1, 300 demos, last checkpoint): stock 26% vs WG2 63%; exact McNemar test on the 45 discordant pairs (41 vs 4): p = 9.3e-9. Chart: [media/charts/act_policy_stock_vs_wg2.png](../../../media/charts/act_policy_stock_vs_wg2.png), video: [media/video/act_stock_vs_wg2_policy.mp4](../../../media/video/act_stock_vs_wg2_policy.mp4).

## Limits

- 5 training seeds per study; two object shapes. The box gain is smaller (+16.4 with 300 demos, p = 0.075; +15.0 with 1,000 demos, p = 0.044) and depends on validation-based checkpoint selection.
- Simulation only, scripted expert demonstrations with no recovery behaviour.
- ACT is a small policy trained from scratch, not the pi0.5 fine-tune planned on Cyberwave (see below). The comparison is between grippers, not between policy types. A Diffusion Policy check (3 seeds, cylinder only) reaches a ceiling with both grippers; there WG2 only speeds up learning.
- The WG2 run was interrupted once at step 16,049 and resumed from its 15,000 step checkpoint; the stock run was not interrupted. Study B runs that were paused resumed from their last checkpoint; runs stopped before their first checkpoint were restarted from scratch with the same seed.

## Cloud pi0.5 fine-tune status

Three pi0.5 fine-tune jobs on Cyberwave (8, 9 and 11 Dec 2026) each ended about 24 hours after creation with an error flag, no error message and 0 credits charged. The third used a LeRobot v3 dataset converted locally, which loads cleanly in LeRobot, so the data format is ruled out. The jobs appear never to have received a GPU. This is being followed up with the Cyberwave team.

## Reproduce

```bash
# LeRobot environment (Python 3.12, CUDA build of PyTorch)
python -m venv .venv_lerobot
.venv_lerobot/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv_lerobot/Scripts/python -m pip install "lerobot[dataset,training]" mujoco imageio imageio-ffmpeg

# convert copies of the demo sets to LeRobot v3.0 (the converter works in place)
python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=local/so101_wg2tcp_pick_s21 --root=datasets_v30/so101_wg2tcp_pick_s21 --push-to-hub=false

# study A seed 1 (train both, evaluate both on the same 100 placements)
bash scripts/run_local_pipeline.sh 1

# study B: 1,000 demos per gripper, 40k steps, seeds 1 to 5, then checkpoint selection
bash scripts/gen_1000.sh
for s in 1 2 3 4 5; do bash scripts/run_policy_pipeline.sh $s cyl 31 40000 0; done
bash scripts/ckpt_select_runs.sh cyl 31 40000 1 2 3 4 5
bash scripts/run_planb_final_test.sh

# contact diagnostics and the scripted expert baseline
bash scripts/run_box_1000.sh   # box, 1,000 demos
python scripts/make_mesh_eval_scenes.py && bash scripts/run_mesh_eval.sh   # contact-model check
bash scripts/run_dp_study.sh   # Diffusion Policy, seeds 1 to 3, with checkpoint selection
# (needs: .venv_lerobot/Scripts/python -m pip install "lerobot[diffusion]==0.7.1")
cd scripts && DIAG=1 ../.venv_lerobot/Scripts/python eval_policy.py <ckpt> wg2tcp 100 2026 out.json
../.venv_lerobot/Scripts/python expert_diag.py wg2tcp 100 2026 expert_wg2.json

# side-by-side video
cd scripts && ../.venv_lerobot/Scripts/python policy_side_by_side.py <stock_ckpt> <wg2_ckpt> 2026 ../media/video/act_stock_vs_wg2_policy.mp4 3 7 13
```
