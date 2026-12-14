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

## Results (training seed 1)

| Checkpoint | Tests | Stock fingers | WG2 shoes |
|---|---|---|---|
| 5,000 steps | 50 (seed 777) | 24% | 46% |
| 20,000 steps | 100 (seed 2026) | **26%** | **63%** |

Paired view of the 100 final tests:

| | WG2 lifted | WG2 missed |
|---|---|---|
| **Stock lifted** | 22 | 4 |
| **Stock missed** | 41 | 33 |

Exact McNemar test on the 45 discordant pairs (41 vs 4): p = 9.3e-9.

Failure types: stock 74 failures, of which 68 never lifted the cylinder (the jaw closed beside it) and 6 lifted then dropped it. WG2 37 failures, 35 never lifted, 2 dropped. Both policies miss more often at the edge of the workspace (far radius, wide bearing), where their aim is worst. The WG2 shoes turn a large share of those near misses into holds, which is the effect the hardware was designed for.

![Pick success of the two policies](../../../media/charts/act_policy_stock_vs_wg2.png)

Video, same three test placements for both policies: [media/video/act_stock_vs_wg2_policy.mp4](../../../media/video/act_stock_vs_wg2_policy.mp4)

## Limits

- One training seed so far; a second seed is running and will be added here.
- Simulation only, one object type (cylinder), scripted expert demonstrations with no recovery behaviour.
- ACT is a small policy trained from scratch, not the pi0.5 fine-tune planned on Cyberwave (see below). The comparison is between grippers, not between policy types.
- The WG2 run was interrupted once at step 16,049 and resumed from its 15,000 step checkpoint; the stock run was not interrupted. The seed 2 repeat runs both without interruption.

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

# train both policies, then evaluate both on the same 100 placements
bash scripts/run_local_pipeline.sh 1

# side-by-side video
cd scripts && ../.venv_lerobot/Scripts/python policy_side_by_side.py <stock_ckpt> <wg2_ckpt> 2026 ../media/video/act_stock_vs_wg2_policy.mp4 3 7 13
```
