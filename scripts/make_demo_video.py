"""Build the CAD to Policy demo video (1920x1080, 30 fps) from the project's renders.

Usage: python scripts/make_demo_video.py [out.mp4]
Needs: pillow, imageio-ffmpeg (both in requirements.txt).
"""
import subprocess, sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "media"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "renders" / "cad_to_policy_demo.mp4"
FF = imageio_ffmpeg.get_ffmpeg_exe()
W, H, FPS = 1920, 1080, 30
BG, FG, ACCENT, MUTED = (13, 17, 23), (240, 244, 248), (34, 211, 238), (150, 160, 175)
FONTS = Path("C:/Windows/Fonts")


def font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        p = FONTS / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def text_center(d, y, s, f, fill):
    w = d.textlength(s, font=f)
    d.text(((W - w) / 2, y), s, font=f, fill=fill)


def card(lines, path):
    """lines: list of (text, size, bold, colour, gap_after)."""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    total = sum(sz + gap for _, sz, _, _, gap in lines)
    y = (H - total) / 2
    for s, sz, b, col, gap in lines:
        text_center(d, y, s, font(sz, b), col)
        y += sz + gap
    d.rectangle([0, H - 8, W, H], fill=ACCENT)
    im.save(path)


def still(img, caption, path, sub=None):
    im = Image.new("RGB", (W, H), BG)
    src = Image.open(img).convert("RGB")
    box_h = H - 200
    src.thumbnail((W - 80, box_h))
    im.paste(src, ((W - src.width) // 2, 40 + (box_h - src.height) // 2))
    d = ImageDraw.Draw(im)
    text_center(d, H - 140, caption, font(44, True), FG)
    if sub:
        text_center(d, H - 82, sub, font(30), MUTED)
    d.rectangle([0, H - 8, W, H], fill=ACCENT)
    im.save(path)


def overlay(caption, sub, path):
    """Transparent caption layer for the 1920x544 side-by-side clips (centred, padded to 1080)."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    text_center(d, 120, caption, font(56, True), FG + (255,))
    text_center(d, 200, sub, font(34), MUTED + (255,))
    d.text((W * 0.25 - d.textlength("Stock SO-101 fingers", font=font(38, True)) / 2, H - 230),
           "Stock SO-101 fingers", font=font(38, True), fill=(248, 113, 113, 255))
    d.text((W * 0.75 - d.textlength("WG2 finger shoes", font=font(38, True)) / 2, H - 230),
           "WG2 finger shoes", font=font(38, True), fill=(74, 222, 128, 255))
    d.rectangle([0, H - 8, W, H], fill=ACCENT + (255,))
    im.save(path)


def run(args):
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y"] + args, check=True)


ENC = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-crf", "20", "-preset", "medium", "-an"]


def seg_image(png, seconds, out):
    run(["-loop", "1", "-t", str(seconds), "-i", str(png),
         "-vf", f"fade=t=in:st=0:d=0.4,fade=t=out:st={seconds - 0.4}:d=0.4"] + ENC + [str(out)])


def seg_clip(mp4, overlay_png, slow, out):
    run(["-i", str(mp4), "-i", str(overlay_png), "-filter_complex",
         f"[0:v]setpts={slow}*PTS,fps={FPS},scale={W}:-2,pad={W}:{H}:0:(oh-ih)/2:color=0x0d1117[v];"
         f"[v][1:v]overlay=0:0,fade=t=in:st=0:d=0.4"] + ENC + [str(out)])


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="demo_"))
    segs = []

    def add_card(name, lines, secs):
        p = tmp / f"{name}.png"; card(lines, p)
        o = tmp / f"{name}.mp4"; seg_image(p, secs, o); segs.append(o)

    def add_still(name, img, cap, secs, sub=None):
        p = tmp / f"{name}.png"; still(img, cap, p, sub)
        o = tmp / f"{name}.mp4"; seg_image(p, secs, o); segs.append(o)

    def add_clip(name, mp4, cap, sub, slow=2.0):
        p = tmp / f"{name}.png"; overlay(cap, sub, p)
        o = tmp / f"{name}.mp4"; seg_clip(mp4, p, slow, o); segs.append(o)

    add_card("01_title", [("CAD to Policy", 110, True, FG, 30),
                          ("Designing robot fingers that forgive imprecise AI", 48, False, ACCENT, 60),
                          ("NEVO DESIGNS  |  Cyberwave Builders Program, Cohort 3", 34, False, MUTED, 0)], 4.5)
    add_card("02_problem", [("The problem", 70, True, ACCENT, 50),
                            ("AI-controlled robots miss their target by 1 to 2 cm.", 50, False, FG, 30),
                            ("At 15 mm aiming error, the stock SO-101 gripper", 50, False, FG, 20),
                            ("picks a cylinder only 50.5% of the time.", 50, True, FG, 0)], 6)
    add_card("03_idea", [("The idea", 70, True, ACCENT, 50),
                         ("Instead of only training a better policy,", 50, False, FG, 20),
                         ("design hardware that tolerates the error, then measure it.", 50, False, FG, 0)], 5)
    cad = MEDIA / "cad"
    add_still("04_cad_tri", cad / "gripper_wg2_trimetric_hd.png", "WG2 bolt-on finger shoes, designed in SolidWorks", 4,
              "Lofted pocket from the real finger's measured sections")
    add_still("05_cad_front", cad / "gripper_wg2_top_hd.png", "Flat 38 mm contact face, TPU pad recess, M3 set screw", 4,
              "25 g and 18 g in PLA, no other changes to the robot")
    add_still("06_cad_iso", cad / "gripper_wg2_dimetric_hd.png", "Slides over the stock fingers, held by one M3 screw", 3.5)
    add_card("07_bench", [("The test", 70, True, ACCENT, 50),
                          ("C++ benchmark on MuJoCo: hundreds of randomized picks", 48, False, FG, 20),
                          ("with deliberate aiming error, then lift, swing and shake.", 48, False, FG, 0)], 5)
    add_clip("08_cyl", MEDIA / "sim" / "trial9" / "side_by_side.mp4", "Same cylinder, same 11.6 mm aiming error",
             "Simulation, shown at half speed")
    add_clip("09_box", MEDIA / "sim" / "box18" / "side_by_side.mp4", "Same box, same 20.8 mm aiming error",
             "Simulation, shown at half speed")
    add_still("10_chart", MEDIA / "charts" / "success_vs_aim_error.png", "Pick success vs aiming error", 6,
              "300 randomized trials per point")
    add_card("11_results", [("Results at 15 mm aiming error", 64, True, ACCENT, 50),
                            ("Cylinders   50.5%  →  97.6%", 60, True, FG, 25),
                            ("Boxes   89.5%  →  99.7%", 60, True, FG, 60),
                            ("At 20 mm: cylinders 34.4% → 84.3%, boxes 76.4% → 96.6%", 40, False, MUTED, 0)], 7)
    add_card("12_next", [("Next", 70, True, ACCENT, 50),
                         ("Fine-tune a π0.5 policy on Cyberwave with stock vs WG2 demonstrations", 44, False, FG, 20),
                         ("to see if better hardware also makes the learned robot better.", 44, False, FG, 60),
                         ("github.com/nevodesigns/cad-to-policy", 44, True, ACCENT, 25),
                         ("SO-101 arm by The Robot Studio", 32, False, MUTED, 0)], 6.5)

    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s.as_posix()}'\n" for s in segs), encoding="utf-8")
    run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(OUT)])
    print(OUT)


if __name__ == "__main__":
    main()
