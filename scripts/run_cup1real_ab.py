"""A/B: CUP1 concept boxes vs SolidWorks pivot pads, grip control v3, same seed and settings.
Usage: python run_cup1real_ab.py [trials=50]
"""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "engine" / "cup_bench.exe"
LAB = ROOT / "sim_exports" / "lab_v1"
TRIALS = sys.argv[1] if len(sys.argv) > 1 else "50"
SCENES = {"concept boxes": "variant_cup1_cup.xml", "SolidWorks pads": "variant_cup1real_cup.xml"}
TARGETS = ["0.25", "0.3", "0.45"]
AIMS = ["0", "5", "10"]
PAT = re.compile(r"captured ([\d.]+)%.*held ([\d.]+)%.*crushed ([\d.]+)%.*OK ([\d.]+)%.*dent mean ([\d.]+) p95 ([\d.]+) mm.*grip mean ([\d.]+) N")


def run(job):
    s, tg, aim = job
    env = dict(os.environ, GRIP_MODE="contact", GRIP_TARGET=tg, CUP_CLEAR_MM="6")
    cmd = [str(EXE), str(LAB / SCENES[s]), TRIALS, "7", "-", aim, "3.5", "300", "3"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "engine", env=env).stdout
    m = PAT.search(out)
    return job, m.groups() if m else out.strip()[-300:]


if __name__ == "__main__":
    jobs = [(s, t, a) for s in SCENES for t in TARGETS for a in AIMS]
    with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 1)) as ex:
        res = list(ex.map(run, jobs))
    print(f"| Pads | Target (N m) | Aim (mm) | Captured | Held | Crushed | Held, not crushed | Dent mean / p95 (mm) | Grip (N) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (s, t, a), r in res:
        if isinstance(r, str):
            print(f"| {s} | {t} | {a} | FAILED: {r} |"); continue
        cap, held, cr, ok, dm, dp, g = r
        print(f"| {s} | {t} | {a} | {cap}% | {held}% | {cr}% | **{ok}%** | {dm} / {dp} | {g} |")
