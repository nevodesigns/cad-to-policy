"""Run the paper cup benchmark over grippers, grip torques and aiming errors (parallel), then summarise.

Usage: python scripts/cup_sweep.py [trials=100] [wall_k=300] [crush_mm=3]
Writes docs/data/cup/<run>.csv per setting and docs/data/cup/summary.md.
"""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "engine" / "cup_bench.exe"
OUT = ROOT / "docs" / "data" / "cup"
TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
WALL_K = sys.argv[2] if len(sys.argv) > 2 else "300"
CRUSH = sys.argv[3] if len(sys.argv) > 3 else "3"
GRIPPERS = {"stock": "variant_stock_cup.xml", "wg2tcp": "variant_wg2tcp_cup.xml"}
TORQUES = ["0.15", "0.2", "0.3", "0.45"]
NOISES = ["0", "10"]
PAT = re.compile(r"valid (\d+).*captured ([\d.]+)%.*held ([\d.]+)%.*crushed ([\d.]+)%.*OK ([\d.]+)%.*dent mean ([\d.]+) p95 ([\d.]+) mm.*grip mean ([\d.]+) N")


def run(job):
    g, tq, nz = job
    csv = OUT / f"cup_{g}_t{tq}_n{nz}_k{WALL_K}.csv"
    cmd = [str(EXE), str(ROOT / "sim_exports" / "lab_v1" / GRIPPERS[g]), str(TRIALS), "7", str(csv), nz, tq, WALL_K, CRUSH]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "engine").stdout
    m = PAT.search(out)
    return job, (m.groups() if m else None), out.strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(g, tq, nz) for g in GRIPPERS for nz in NOISES for tq in TORQUES]
    with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 1)) as ex:
        results = list(ex.map(run, jobs))
    lines = [f"# Paper cup sweep ({TRIALS} trials per row, wall k {WALL_K} N/m per panel, crushed = dent > {CRUSH} mm)", "",
             "| Gripper | Aim error (mm) | Grip torque (N m) | Captured | Held | Crushed | Held, not crushed | Dent mean / p95 (mm) | Grip force (N) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (g, tq, nz), r, raw in results:
        if not r:
            lines.append(f"| {g} | {nz} | {tq} | run failed | | | | | |"); print(raw); continue
        valid, cap, held, crush, ok, dm, dp, gf = r
        lines.append(f"| {g} | {nz} | {tq} | {cap}% | {held}% | {crush}% | **{ok}%** | {dm} / {dp} | {gf} |")
    text = "\n".join(lines) + "\n"
    (OUT / f"summary_k{WALL_K}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
