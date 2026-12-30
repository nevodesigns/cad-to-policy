"""One-image evidence poster for the submission form (3600 px wide): design, method, results, why, robustness.
Usage: python scripts/make_evidence_poster.py [out.png]
"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "media"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "renders" / "evidence_poster.png"
W, PAD = 3600, 40
BG, FG, ACC, MUT = (13, 17, 23), (240, 244, 248), (34, 211, 238), (150, 160, 175)


def f(sz, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if bold else "segoeui.ttf"), sz)


def tile(path, w, h):
    im = Image.open(path).convert("RGB"); im.thumbnail((w, h))
    t = Image.new("RGB", (w, h), (255, 255, 255) if im.getpixel((5, 5))[0] > 200 else BG)
    t.paste(im, ((w - im.width) // 2, (h - im.height) // 2)); return t


rows = [  # (heading, [(image, caption)], row height)
    ("1  Design: WG2 bolt-on finger shoes (SolidWorks, native feature tree, 25 g + 18 g PLA)",
     [(M / "cad/gripper_wg2_trimetric_hd.png", "Fitted on the SO-101 gripper"), (M / "cad/gripper_wg2_top_hd.png", "38 mm flat face, TPU recess"),
      (M / "cad/gripper_wg2_side_hd.png", "Pocket lofted from the finger's measured sections")], 820),
    ("2  Scripted C++ / MuJoCo benchmark: success vs aiming error, 300 trials per point",
     [(M / "charts/act_dose_response_aim_error.png", "WG2 ahead from 5 mm aiming error up, both contact models, both shapes")], 1500),
    ("3  Learned policy (ACT), 1,000 demos per gripper, 5 seeds, 100 unseen placements",
     [(M / "video/act_1000demos_seed4_stock_vs_wg2_still.png", "Same placement: stock misses, WG2 lifts"),
      (M / "charts/act_policy_5seeds_1000demos.png", "82.8% vs 48.0%, 5/5 seeds; same aim error, WG2 still holds")], 1000),
    ("4  Why it works, and robustness checks",
     [(M / "charts/act_failure_classes_all_studies.png", "Contact log: stock knocks the object away with one finger"),
      (M / "charts/act_a2_contact_model_check.png", "Exact SolidWorks contacts: gain unchanged")], 1000),
    ("5  Every study and the selection protocol",
     [(M / "charts/act_summary_all_studies.png", "Mean of 5 seeds per study"),
      (M / "charts/act_validation_curves_all_studies.png", "Checkpoints chosen on validation only")], 900),
]
tiles = []
for head, items, h in rows:
    n = len(items); w = (W - PAD * (n + 1)) // n
    tiles.append((head, [(tile(p, w, h), c) for p, c in items], h, w))
H = 380 + sum(h + 210 for _, _, h, _ in tiles) + 160
im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
d.text((PAD, 50), "CAD to Policy: robot fingers that forgive imprecise AI", font=f(110, True), fill=FG)
d.text((PAD, 200), "NEVO DESIGNS  |  Cyberwave Builders Cohort 3, Simulation Track  |  github.com/nevodesigns/cad-to-policy",
       font=f(56), fill=ACC)
y = 380
for head, ts, h, w in tiles:
    d.text((PAD, y), head, font=f(64, True), fill=FG); y += 100
    for i, (t, cap) in enumerate(ts):
        x = PAD + i * (w + PAD); im.paste(t, (x, y))
        d.text((x, y + h + 14), cap, font=f(46), fill=MUT)
    y += h + 110
d.text((PAD, H - 120), "All numbers from simulation (MuJoCo). Result files, code and CAD in the repository.", font=f(48), fill=MUT)
im.save(OUT); print(OUT, im.size)
