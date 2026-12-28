"""A9 summary: friction / soft-pad baseline vs geometry. Reads docs/results/benchmark/friction_baseline_results.txt and the
dose-response baseline media/charts/curve_data.txt; writes a 2-panel chart. Run with .venv."""
import re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1]
data = {}
for line in (R / "docs/results/benchmark/friction_baseline_results.txt").read_text().splitlines():
    m = re.match(r"(\d+) (\S+) (cyl|box) .*PASS ([0-9.]+)%", line)
    if m: data.setdefault((m[2], m[3]), {})[int(m[1])] = float(m[4])
for line in (R / "media/charts/curve_data.txt").read_text().splitlines():
    m = re.match(r"(\d+) (stock|wg2tcp) (cyl|box) PASS ([0-9.]+)", line)
    if m: data.setdefault((m[2] + "_base", m[3]), {})[int(m[1])] = float(m[4])
series = [("stock_base", "Stock, friction 0.6 (original)", "#f2b27a", "-"),
          ("fric_stock_mu10", "Stock, friction 1.0", "#e08a3c", "-"),
          ("fric_stock_mu15_c4", "Stock, friction 1.5 + torsional", "#c2621a", "-"),
          ("fric_stock_mu20_c6", "Stock, friction 2.0 + torsional + rolling", "#8a3f08", "-"),
          ("fric_stock_soft_mu15_c4", "Stock, soft pad, friction 1.5", "#9a9a9a", "--"),
          ("wg2tcp_base", "WG2, friction 0.6 (original)", "#7fb2ea", "-"),
          ("fric_wg2_mu15_c4", "WG2, friction 1.5 + torsional", "#1f5fb0", "-")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
for ax, sh, title in zip(axes, ["cyl", "box"], ["Cylinder", "Box"]):
    for key, lab, col, ls in series:
        d = data.get((key, sh));
        if not d: continue
        xs = sorted(x for x in d if x <= 25)
        ax.plot(xs, [d[x] for x in xs], color=col, ls=ls, lw=2, marker="o", ms=4, label=lab)
    ax.set_title(title, fontsize=11); ax.set_xlabel("Aiming error (mm)"); ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(0, 102)
axes[0].set_ylabel("Grasp success (%)")
axes[1].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle("More grip is not the fix: friction and soft pads vs WG2 geometry (scripted benchmark, 300 trials per point, simulation)", fontsize=10)
fig.tight_layout(); out = R / "media/charts/friction_baseline.png"; fig.savefig(out); print(out)
for sh in ["cyl", "box"]:
    print(sh, {k: data[(k, sh)].get(15) for k, *_ in series if (k, sh) in data})
