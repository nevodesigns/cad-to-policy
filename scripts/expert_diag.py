"""Scripted-expert baseline for the policy diagnostics (aim error, push, contacts, time to lift).

Runs the same scripted IK expert that generated the demos (gen_demos.py) on the SAME test placements as
eval_policy.py (same seed, same random draws: scale, mass, radius, bearing) and records the diagnostics with the
same definitions as eval_policy.py DIAG=1. This tells how large the pad-midpoint aim error and the push are for a
grasp that is aimed exactly by the planner, so policy aim errors can be read against it.

Usage (.venv_lerobot): python expert_diag.py <variant: stock|wg2tcp> <n_episodes> <seed> <out_json>
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import mujoco
from gen_demos import SEGMENTS, FPS, plan, set_object_size

ROOT = Path(__file__).resolve().parent.parent
SHAPE = os.environ.get("OBJ_SHAPE", "cyl")
STEPS = 70


def main():
    variant, n, seed, out_json = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    scene = ROOT / "sim_exports" / "lab_v1" / f"demo_{variant}_{SHAPE}.xml"
    m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m)
    acts = [next(i for i in range(m.nu) if m.actuator(i).name.endswith(f"___{k}")) for k in range(1, 7)]
    qadr = [m.jnt_qposadr[m.actuator_trnid[a][0]] for a in acts]
    obj = m.body("obj").id; oq = m.jnt_qposadr[m.body_jntadr[obj]]; og = m.geom("obj_geom").id
    size0, mass0, inertia0 = m.geom_size[og].copy(), float(m.body_mass[obj]), m.body_inertia[obj].copy()
    side = {}
    for b in range(m.nbody):
        n_ = m.body(b).name
        if n_.endswith("__jaw") or n_ == "wg1_jaw_shoe":
            side[b] = "moving"
        elif n_.endswith("__gripper") or n_ == "wg1_fixed_shoe":
            side[b] = "fixed"
        elif "__" in n_:
            side[b] = "robot"
    pads = [i for i in range(m.ngeom) if m.geom(i).name.endswith(("__fixed_finger_pad", "__moving_finger_pad"))
            or m.geom(i).name in ("wg1_fixed_plate", "wg1_jaw_plate")]
    pads = [i for i in pads if m.geom_contype[i] or m.geom_conaffinity[i]]
    spf = int(round(1.0 / FPS / m.opt.timestep))
    rng = np.random.default_rng(seed)   # same draw order as eval_policy.py
    results = []
    t0 = time.time()
    for ep in range(n):
        mujoco.mj_resetData(m, d)
        s = rng.uniform(0.8, 1.2); mass = rng.uniform(0.02, 0.06)
        half_h = set_object_size(m, og, size0, s)
        m.body_mass[obj] = mass; m.body_inertia[obj] = inertia0 * (mass / mass0) * s * s
        mujoco.mj_setConst(m, d)
        r, th = rng.uniform(0.16, 0.25), -math.pi / 2 + rng.uniform(-0.6, 0.6)
        ox, oy = r * math.cos(th), r * math.sin(th)
        d.qpos[oq:oq + 7] = [ox, oy, half_h + 0.0005, 1, 0, 0, 0]
        p = plan(scene, ox, oy, 0.05)
        tcp_z = max(half_h * 1.2, p["tip"] + 0.004)
        p = plan(scene, ox, oy, tcp_z)
        q = p["home"] + [p["open"]]
        for i, a in enumerate(acts):
            d.qpos[qadr[i]] = q[i]; d.ctrl[a] = q[i]
        mujoco.mj_forward(m, d)
        xy0 = np.array([ox, oy]); low_z = None; max_z = 0.0; t = 0
        dg = {"touch_moving": False, "touch_fixed": False, "touch_both_same_step": False, "touch_other_robot": False,
              "t_lift10_s": None, "max_push_mm": 0.0, "aim_at_lowest_mm": None, "aim_vs_start_mm": None}
        cmds = []
        for name, key, dur, jaw in SEGMENTS:
            target = p[key] + [p[jaw]]; k_n = max(1, int(round(dur * FPS))); start = list(q)
            for k in range(1, k_n + 1):
                a_ = (k / k_n) ** 2 * (3 - 2 * k / k_n)
                cmds.append([s0 + (t_ - s0) * a_ for s0, t_ in zip(start, target)])
            q = target
        cmds += [cmds[-1]] * max(0, STEPS - len(cmds))   # hold to the same 7 s horizon as the policy eval
        for t, cmd in enumerate(cmds[:STEPS]):
            for i, a in enumerate(acts):
                d.ctrl[a] = cmd[i]
            for _ in range(spf):
                mujoco.mj_step(m, d)
                sides = set()
                for b1, b2 in m.geom_bodyid[d.contact.geom[:d.ncon]] if d.ncon else []:
                    if obj in (b1, b2):
                        other = b2 if b1 == obj else b1
                        if other in side:
                            sides.add(side[other])
                dg["touch_moving"] |= "moving" in sides; dg["touch_fixed"] |= "fixed" in sides
                dg["touch_other_robot"] |= "robot" in sides
                dg["touch_both_same_step"] |= {"moving", "fixed"} <= sides
                if d.xpos[obj][2] - half_h < 0.005:
                    dg["max_push_mm"] = max(dg["max_push_mm"], float(np.linalg.norm(d.xpos[obj][:2] - xy0)) * 1000)
            max_z = max(max_z, d.xpos[obj][2] - half_h)
            mid = d.geom_xpos[pads].mean(0)
            if len(pads) == 2 and (low_z is None or mid[2] < low_z) and dg["t_lift10_s"] is None:
                low_z = mid[2]
                dg["aim_at_lowest_mm"] = round(float(np.linalg.norm(mid[:2] - d.xpos[obj][:2])) * 1000, 1)
                dg["aim_vs_start_mm"] = round(float(np.linalg.norm(mid[:2] - xy0)) * 1000, 1)
            if dg["t_lift10_s"] is None and d.xpos[obj][2] - half_h > 0.010:
                dg["t_lift10_s"] = round((t + 1) / FPS, 1)
        lift = float(d.xpos[obj][2] - half_h)
        dg["max_push_mm"] = round(dg["max_push_mm"], 1)
        results.append({"ep": ep, "obj_xy": [ox, oy], "scale": s, "mass_kg": mass, "plan_err_mm": p["err_mm"],
                        "final_lift_mm": round(lift * 1000, 1), "max_lift_mm": round(max_z * 1000, 1),
                        "success": bool(lift > 0.035), "diag": dg})
        print(f"ep {ep:3d} {'OK  ' if lift > 0.035 else 'FAIL'} aim_start {dg['aim_vs_start_mm']} push {dg['max_push_mm']} ({time.time()-t0:.0f} s)", flush=True)
    rate = sum(r["success"] for r in results) / max(1, n)
    summary = {"checkpoint": "scripted_expert", "variant": variant, "shape": SHAPE, "episodes": n, "seed": seed,
               "success_rate": rate, "steps": STEPS, "fps": FPS, "results": results}
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
