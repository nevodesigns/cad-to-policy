"""v4 slip-adaptive grip sweep on the SolidWorks CUP1 pads. Usage: python run_v4_sweep.py trials 'start,step,max,slip;...' aims"""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "engine" / "cup_bench.exe"
SCENE = os.environ.get("SCENE", "variant_cup1real_cup.xml")
TRIALS = sys.argv[1]
CFGS = [c.split(",") for c in sys.argv[2].split(";")]
AIMS = sys.argv[3].split(",")
PAT = re.compile(r"captured ([\d.]+)%.*held ([\d.]+)%.*crushed ([\d.]+)%.*OK ([\d.]+)%.*dent mean ([\d.]+) p95 ([\d.]+) mm.*grip mean ([\d.]+) N")
PAT2 = re.compile(r"tightenings mean ([\d.]+).*level mean ([\d.]+)")
def run(job):
    (st, stp, mx, sl), aim = job
    env = dict(os.environ, GRIP_MODE="contact", GRIP_TARGET=st, GRIP_SLIP="1", GRIP_STEP=stp, GRIP_MAX=mx, SLIP_MM=sl, CUP_CLEAR_MM="6")
    out = subprocess.run([str(EXE), str(ROOT / "sim_exports/lab_v1" / SCENE), TRIALS, "7", "-", aim, "3.5", "300", "3"],
                         capture_output=True, text=True, cwd=ROOT / "engine", env=env).stdout
    m, m2 = PAT.search(out), PAT2.search(out)
    return job, (m.groups() + m2.groups()) if m and m2 else out[-300:]
jobs = [(c, a) for c in CFGS for a in AIMS]
with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 1)) as ex:
    res = list(ex.map(run, jobs))
print(f"v4 on {SCENE}, {TRIALS} trials, seed 7, k 300, crush > 3 mm, clear 6 mm")
print("| Start | Step | Max | Slip (mm) | Aim (mm) | Captured | Held | Crushed | Held, not crushed | Dent mean / p95 | Grip (N) | Steps | Final level |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for ((st, stp, mx, sl), a), r in res:
    if isinstance(r, str): print(f"| {st} | {stp} | {mx} | {sl} | {a} | FAILED {r} |"); continue
    cap, held, cr, ok, dm, dp, g, nt, lv = r
    print(f"| {st} | {stp} | {mx} | {sl} | {a} | {cap}% | {held}% | {cr}% | **{ok}%** | {dm} / {dp} | {g} | {nt} | {lv} |")
