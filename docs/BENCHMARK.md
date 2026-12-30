# Grasp benchmark (engine/grasp_bench_v2.cpp)

C++ (MuJoCo C API) benchmark used to score finger designs. Status: working, 8 Dec 2026; geometry cross-check added 9 Dec 2026 (see the end of this file).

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

## Geometry cross-check: SolidWorks shoe geometry vs box approximation (9 Dec 2026)

### How the shoes enter the physics
- The WG2 shoes are designed in SolidWorks (`cad/WG2_jaw_shoe.SLDPRT`, `cad/WG2_fixed_shoe.SLDPRT`). Mass and centre of mass always come from SolidWorks mass properties (25.0 g and 18.0 g in PLA).
- **Headline results (box approximation):** in `scripts/make_variants.py` each shoe is two boxes, a face plate and a sleeve, placed and sized from the CAD (the first shoe version, WG1; WG2 kept the same contact geometry with its own mass and centre of mass). The stock SO-101 finger pads are boxes in the exported model as well, so both grippers use MuJoCo's dedicated box contact routines.
- **Exact geometry:** the shoes are exported from SolidWorks as STL (`cad/WG2_*_shoe_partframe.stl`) and used directly for collision.

### Why the exact geometry is split into pieces
MuJoCo collides with the convex hull of a mesh. One hull per shoe fills the step between the wide face plate and the narrower sleeve, which the printed part does not have. `scripts/make_wg2parts_variants.py` cuts each STL with a plane at the back of the face plate and gives MuJoCo two convex pieces per shoe (face plate, sleeve), so the step stays empty. The sleeve pocket is filled by the finger anyway, and the 1.5 mm TPU recess is filled, as a fitted pad would be. `scripts/make_wg2mesh_variants.py` builds the single-hull version for comparison.

Checks: the box model and the exact geometry agree to about 1 mm in overall extent, the flat contact faces match (jaw shoe 49 x 37.5 mm vs 46 x 38 mm boxes, fixed shoe 37.5 x 37 mm vs 38 x 35 mm), the closest shoe-to-shoe gap fully open is 70.6 mm vs 71.1 mm, and no geometry clashes with the arm.

### Contact method matters as much as shape
Primitive shapes and meshes use different contact routines in MuJoCo. `scripts/make_contact_controls.py` keeps the geometry identical and only switches the method, by giving MuJoCo the same boxes as box-shaped meshes.

Cylinders, 15 mm aiming error, 300 trials, seed 13, yaw noise 10 deg:

| WG2 representation | Contact routine | Pass |
|---|---|---|
| Plate + sleeve boxes (headline) | box primitives | 97.6% |
| Same boxes as meshes | mesh | 83.0% |
| Exact SolidWorks geometry, split into plate + sleeve | mesh | 87.1% |
| Exact SolidWorks geometry, single hull | mesh | 77.6% |
| Stock pads as boxes (headline) | box primitives | 50.5% |
| Stock pads as box-shaped meshes | mesh | 27.8% |

- With identical geometry, switching from box primitives to meshes lowers both grippers (WG2 97.6 to 83.0, stock 50.5 to 27.8).
- Under the same mesh routine, the exact SolidWorks shape scores higher than the box approximation (87.1 vs 83.0), so the box model did not flatter the design.
- The single hull is the least faithful representation (it adds material in the step) and scores lowest.

### Fair comparison with the exact geometry
Both grippers through the mesh routine, WG2 as the split SolidWorks geometry, 300 trials per cell:

| Aiming error (mm) | 0 | 5 | 10 | 15 | 20 | 25 |
|---|---|---|---|---|---|---|
| Stock, cylinder | 47.3% | 50.2% | 42.8% | 27.8% | 21.1% | 16.7% |
| WG2 (SolidWorks geometry), cylinder | 96.6% | 96.6% | 93.6% | 87.1% | 73.2% | 59.7% |
| Stock, box | 97.3% | 96.7% | 87.2% | 69.9% | 55.6% | 46.2% |
| WG2 (SolidWorks geometry), box | 100% | 100% | 100% | 99.0% | 91.2% | 78.8% |

### Reading the two result sets
- With mesh contacts WG2 beats stock at every aiming error. With box primitives it is ahead from 5 mm up; with no aiming error both pass 99 to 100% (cylinder: stock 99.7%, WG2 99.3%).
- The mesh routine is harsher on the stock pads: a centred cylinder passes only 47.3% of the time, against 99.7% with box primitives, which a real SO-101 is not expected to show. The headline table keeps the box primitives because the stock pads are boxes in the exported SO-101 model and that is MuJoCo's dedicated routine for them.
- Absolute percentages depend on the contact routine, so numbers from the two sets should not be mixed.

### Reproduce
```
python scripts/make_wg2parts_variants.py      # exact SolidWorks geometry, split
python scripts/make_wg2mesh_variants.py       # exact geometry, single hull
python scripts/make_contact_controls.py       # same boxes as meshes (stock and WG2)
cd engine
./grasp_bench_v2.exe ../sim_exports/lab_v1/variant_wg2parts_cyl.xml 300 13 - 15 10
./grasp_bench_v2.exe ../sim_exports/lab_v1/variant_stockmesh_cyl.xml 300 13 - 15 10
```

## Friction and soft-pad baseline: can grippier stock pads close the gap? (28 Dec 2026)

Pad friction only is changed on the stock fingers (object friction 0.8 unchanged): sliding friction 1.0; 1.5 with torsional friction (condim 4, rubber-like); 2.0 with torsional and rolling friction (condim 6); and 1.5 with a soft, compliant contact (solref 0.02 s, solimp 0.7/0.9/3 mm). WG2 is also run with the rubber-like setting. 300 trials per point, seed 13, yaw noise 10 deg, same settings as the headline table; the original stock 15 mm cylinder result reproduced exactly (50.5%) before the sweep.

| 15 mm aiming error | Cylinder | Box |
|---|---|---|
| Stock, friction 0.6 (original) | 50.5% | 89.5% |
| Stock, friction 1.0 | 50.5% | 91.9% |
| Stock, friction 1.5 + torsional | 51.5% | 89.2% |
| Stock, friction 2.0 + torsional + rolling | 47.8% | 87.5% |
| Stock, soft pad, friction 1.5 | 17.4% | 48.0% |
| WG2, friction 0.6 (original) | 97.6% | 99.7% |
| WG2, friction 1.5 + torsional | 100% | 100% |

- More friction does not rescue the stock fingers: from 0.6 to 2.0, stock success at 15 mm moves by at most about 4 points. With a large aiming error the stock pads do not get around the object (only 55 to 63% of cylinder trials are captured at 15 mm, whatever the friction), so grip cannot compensate.
- Friction and geometry are complementary: WG2 with rubber-like friction improves further at large errors (cylinder at 20 mm: 84.3% to 95.3%; at 25 mm: 71.5% to 80.6%), which supports fitting the TPU pad.
- The simple soft-contact setting scored lowest, failing mostly on slip in the gripper frame. It is a crude model of a compliant pad, so we only conclude that it did not help.

![Friction and soft-pad baseline vs WG2](../media/charts/friction_baseline.png)

All points 0 to 25 mm: [docs/results/benchmark/friction_baseline_results.txt](results/benchmark/friction_baseline_results.txt). Reproduce: `python scripts/make_friction_variants.py && bash scripts/run_friction_baseline.sh`, then copy `runs_local/friction_baseline/results.txt` to `docs/results/benchmark/` and run `python scripts/paper_friction_summary.py`.
