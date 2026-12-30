"""Redraws media/charts/act_policy_5seeds_1000demos.png with every bar computed from the raw eval files.

Left: per-seed test success (runs_local/eval_ckpt, validation-selected checkpoints, test seed 2026).
Right: success by excess aim over the scripted expert on the same placement (runs_local/eval_diag_v2),
all 500 episodes per gripper (no episode is dropped: the top bin is open-ended).
Run: .venv/Scripts/python.exe scripts/make_act_1000_chart.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "runs_local"
OUT = ROOT / "media" / "charts" / "act_policy_5seeds_1000demos.png"
TAG = "s31_40000"
GREY, ORANGE, INK, MUTED, GRID = "#8C9099", "#C4661A", "#222222", "#555555", "#E6E6E6"


def load(p):
    return json.loads(Path(p).read_text())


per_seed = {}
for v in ("stock", "wg2tcp"):
    vals = []
    for s in range(1, 6):
        fs = sorted((R / "eval_ckpt").glob(f"act_{v}_{TAG}_seed{s}_best_*_test2026.json"))
        assert len(fs) == 1, fs
        vals.append(int(sum(e["success"] for e in load(fs[0])["results"])))
    per_seed[v] = vals

BINS = [(-1e9, 5, "under 5"), (5, 10, "5-10"), (10, 20, "10-20"), (20, 1e9, "over 20")]
bins, medians = {}, {}
for v in ("stock", "wg2tcp"):
    ex = [e["diag"]["aim_vs_start_mm"] for e in load(R / "eval_diag_v2" / f"expert_{v}_cyl_test2026_diag.json")["results"]]
    exc, ok = [], []
    for f in sorted((R / "eval_diag_v2").glob(f"act_{v}_{TAG}_seed*_best_*_test2026_diag_cpu.json")):
        for e, a in zip(load(f)["results"], ex):
            exc.append(e["diag"]["aim_vs_start_mm"] - a)
            ok.append(e["success"])
    exc, ok = np.array(exc), np.array(ok)
    assert len(ok) == 500, len(ok)
    counts = [int(((exc >= lo) & (exc < hi)).sum()) for lo, hi, _ in BINS]
    assert sum(counts) == 500, counts
    bins[v] = [round(100 * ok[(exc >= lo) & (exc < hi)].mean()) for lo, hi, _ in BINS]
    medians[v] = float(np.median(exc))
    print(v, "per seed", per_seed[v], "bins", bins[v], "n", counts, "median excess", round(medians[v], 1))

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7), dpi=150)
w = 0.34


def bars(ax, xs, s, g):
    for x, val, c, dx in [(xs, s, GREY, -w / 2 - 0.02), (xs, g, ORANGE, w / 2 + 0.02)]:
        rects = ax.bar(np.array(x) + dx, val, w, color=c, zorder=3)
        for r, t in zip(rects, val):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 2, f"{t}", ha="center", va="bottom", fontsize=13, color=INK)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color=GRID, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#C8CDD3")
    ax.tick_params(colors=MUTED)


x = np.arange(5)
bars(a1, x, per_seed["stock"], per_seed["wg2tcp"])
a1.set_xticks(x, [f"Seed {i}" for i in range(1, 6)], fontsize=15)
a1.set_ylabel("Success (%)", color=MUTED)
a1.set_title(f"Pick success on 100 unseen placements\nmean: WG2 {np.mean(per_seed['wg2tcp']):.1f}%  vs  stock {np.mean(per_seed['stock']):.1f}%",
             loc="left", fontsize=17, color=INK)
from matplotlib.patches import Patch
a1.legend(handles=[Patch(color=GREY, label="Stock fingers"), Patch(color=ORANGE, label="WG2 shoes")],
          loc="upper left", ncol=2, frameon=False, fontsize=15)

x2 = np.arange(4)
bars(a2, x2, bins["stock"], bins["wg2tcp"])
a2.set_xticks(x2, [b[2] for b in BINS], fontsize=15)
a2.set_xlabel("How far the AI's grasp was off, beyond a perfect grasp (mm)", color=MUTED, fontsize=15)
a2.set_title(f"Same aiming error, different outcome\nboth policies are off by ~{round((medians['stock'] + medians['wg2tcp']) / 2)} mm (median)",
             loc="left", fontsize=17, color=INK)
fig.text(0.01, 0.01, "ACT policy, 1,000 sim demos per gripper, 5 training seeds, MuJoCo, SO-101. Checkpoint chosen on separate validation "
         "placements. Right: all 500 test episodes per gripper.", fontsize=11, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT, facecolor="white")
print("saved", OUT)
