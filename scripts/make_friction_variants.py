"""Friction / soft-pad baseline: can grippier or softer STOCK pads close the gap to WG2?
Builds stock-finger scenes with higher sliding friction, torsional/rolling friction (condim 4 and 6)
and a soft, compliant pad contact, plus WG2 with the same rubber-like friction for a fair comparison.
Writes sim_exports/lab_v1/variant_fric_<name>_{cyl,box}.xml. Run with the project .venv.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_variants as mv

# name: (mu, condim, torsional, soft)   soft = compliant pad contact (solref 0.02 s, wider solimp)
STOCK = {
    "stock_mu10": (1.0, 3, 0.005, False),
    "stock_mu15_c4": (1.5, 4, 0.02, False),
    "stock_mu20_c6": (2.0, 6, 0.03, False),
    "stock_soft_mu15_c4": (1.5, 4, 0.02, True),
}
WG2 = {"wg2_mu15_c4": (1.5, 4, 0.02)}
SOFT_SOLREF = [0.02, 1.0]
SOFT_SOLIMP = [0.7, 0.9, 0.003, 0.5, 2.0]


def soften(path):
    import mujoco
    spec = mujoco.MjSpec.from_file(str(path))
    for g in spec.geoms:
        if g.name.endswith("finger_pad"):
            g.solref = SOFT_SOLREF
            g.solimp = SOFT_SOLIMP
    spec.compile()
    path.write_text(spec.to_xml(), encoding="utf-8")


if __name__ == "__main__":
    for shape in mv.SHAPES:
        for name, (mu, cd, tor, soft) in STOCK.items():
            p = mv.build(f"fric_{name}", mu, cd, tor, shape)
            if soft:
                soften(p)
            print(p.name)
        for name, (mu, cd, tor) in WG2.items():
            print(mv.build_wg1(f"fric_{name}", shape, mu=mu, condim=cd, torsional=tor, shoes=mv.WG2, recalibrate_tcp=True).name)
