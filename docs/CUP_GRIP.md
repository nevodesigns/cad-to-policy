# Paper cup pick: pivot pads and slip-adaptive grip

A follow-up to the main benchmark. Can the SO-101 pick a light paper cup off-centre without crushing it, using only
what its STS3215 servos report (present position and present load)? Simulation only.

## Cup model and the test

- Cup: rim 50 mm, base 38 mm, height 55 mm, 5 g. The SolidWorks reference part is `cad/paper_cup/`.
- In MuJoCo the wall is 24 sprung panels (slide joints, stiffness 300 N/m each) on a base disc, so it can dent.
  Built by `scripts/make_cup_variants.py`.
- Each trial (`engine/cup_bench.cpp`): random cup position, aiming error of up to +-N mm per axis, straight-down
  approach with the fixed finger placed 6 mm outside the seen rim, close, lift 7 cm, fast base swing, shake.
- **Held**: still in the gripper after the swing and shake, slip under 15 mm. **Crushed**: the deepest panel dent
  went over 3 mm. **Success = held and not crushed.**

## Why flat finger faces fail on a cup

The SO-101 jaw face turns with the jaw. A 50 mm cup is touched at a jaw angle of about 1.04 rad, so a flat jaw face
meets the cup wall at about 60 degrees and loads it on an edge. More grip force then dents the cup instead of
holding it. With only a torque limit (v1), the stock fingers held the cup but dented it 3.5 to 17.5 mm, and no
setting gave a clean pick (`docs/results/cup/v1_torque_limit_100_trials.md`).

## CUP1 pivot pads (SolidWorks)

Self-aligning pads that swing on a 2 mm steel pin, so the pad face lies flat on the cup wall at any jaw opening.
All parts are native SolidWorks features (extrude, cut-extrude, fillet), in `cad/cup1/`:

| Part | What it is |
|---|---|
| `CUP1_jaw_pivot_pad` | 16 x 30 x 3 mm pad, 12 mm knuckle, 2.1 mm pin bore, 0.8 mm rounded face edges, 2.2 g in PLA |
| `CUP1_fixed_pivot_pad` | same with a 20 mm pad, 2.6 g |
| `CUP1_jaw_shoe`, `CUP1_fixed_shoe` | the WG2 shoes with a clevis: two cheeks either side of a 12.5 mm slot, 2 mm dowel bore |

In simulation (`scripts/make_cup1real_variants.py`) each pad is a hinged body. Contact uses the convex hull of the
pad plate from the SolidWorks STL, mass comes from the SolidWorks volume, and the swing limits come from where the
pad would hit the shoe face (jaw +-55 degrees, fixed +-15 degrees). A light return spring is assumed.

## Grip control

Built up in steps, all in `engine/cup_bench.cpp` (environment variables select the mode):

| Version | Idea |
|---|---|
| v1 | close fully with the torque capped (`grip_torque` argument) |
| v2 | detect contact from the servo load and stop a fixed angle past it (`GRIP_MODE=contact`, `GRIP_SQUEEZE`) |
| v3 | close until the servo load reaches a target grip level, then hold it (`GRIP_TARGET`) |
| v4 | slip-adaptive (`GRIP_SLIP=1`): start gentle, test lift 1 cm, if the cup slips set it down, grip one step harder and try again; keep watching through the lift and shake (`GRIP_STEP`, `GRIP_MAX`, `SLIP_MM`) |

## Results

200 trials per row, seed 7, aiming error up to 0, 5 or 10 mm, success = held and not crushed:

| Gripper and control | 0 mm | 5 mm | 10 mm | Mean dent at 0 mm |
|---|---|---|---|---|
| Stock fingers, v4 (start 0.2, step 0.05, max 0.4 N m) | 0% | 0% | 0% | 7.2 mm |
| Pivot pads (concept boxes), v3 at 0.3 N m | 29.5% | 25.0% | 20.5% | 2.9 mm |
| Pivot pads (SolidWorks), v3 at 0.3 N m | 64.0% | 49.5% | 32.0% | 2.4 mm |
| **Pivot pads (SolidWorks), v4 (start 0.2, step 0.05, max 0.4 N m)** | **92.5%** | **81.5%** | **62.0%** | 2.9 mm |

Full tables, including captured, held and crushed rates, are in `docs/results/cup/`. The v4 settings were picked from
a 50-trial sweep (`v4_settings_sweep_50_trials.md`) and then confirmed with 200 trials.

Video: `media/video/cup_v4_stock_vs_pivot_pads.mp4` (same pick, same 9.6 mm aiming error; stock dents the cup
8.2 mm, the pivot pads 2.3 mm).

## Limits (read before quoting these numbers)

- The cup is a model: panel stiffness (300 N/m) and the 3 mm crush threshold are assumptions, not measured on a real cup.
- v4 needs a slip signal. The simulation uses the cup position relative to the gripper, sampled at 30 Hz with 0.5 mm
  noise, standing in for wrist-camera tracking. That tracking is not built on the real robot yet.
- In v4 the grip usually ends at its maximum during the swing and shake, so most of the gain comes from starting
  gently and the test lift with re-seating, not from finding the lightest grip that works.
- The clevis cheeks sit behind the pads and are left out of the collision model; the pad return spring is not in the CAD yet.
- Not tested on hardware.

## Reproduce

```
python scripts/make_cup_variants.py
python scripts/make_wg2parts_variants.py
python scripts/make_cup1_variants.py
python scripts/make_cup1real_variants.py
# build engine/cup_bench (see README), then:
python scripts/run_cup1real_ab.py 200                                   # v3: concept vs SolidWorks pads
python scripts/run_v4_sweep.py 200 "0.2,0.05,0.4,2" 0,5,10              # v4 on the SolidWorks pads
SCENE=variant_stock_cup.xml python scripts/run_v4_sweep.py 200 "0.2,0.05,0.4,2" 0,5,10   # v4 on stock
```
