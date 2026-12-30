"""CAD to Policy demo video, final cut (1920x1080, 30 fps, under 3 minutes).

Story: problem -> design (SolidWorks) -> scripted benchmark -> learned-policy study (5 seeds, unseen placements)
-> why it works (contact log, same aiming error) -> robustness (exact SolidWorks contacts, box, more data)
-> honest limits. Every number on screen comes from the result files in docs/results/ and media/charts/.

Usage: python scripts/make_demo_video_v2.py [out.mp4]
Needs: pillow, imageio-ffmpeg; inputs listed in CLIPS/CHARTS below.
"""
import sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_demo_video import (W, H, FPS, BG, FG, ACCENT, MUTED, MEDIA, font, text_center, card, still, overlay,
                             run, ENC, seg_image, seg_clip)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "renders" / "cad_to_policy_demo_v2.mp4"
CH = MEDIA / "charts"
GOOD, BAD = (74, 222, 128), (248, 113, 113)


def policy_overlay(caption, sub, path):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    text_center(d, 40, caption, font(52, True), FG + (255,))
    text_center(d, 108, sub, font(32), MUTED + (255,))
    d.rectangle([0, H - 8, W, H], fill=ACCENT + (255,))
    im.save(path)


def seg_policy(mp4, overlay_png, speed, out):
    """1086x540 side-by-side policy clip, scaled to 1760 wide under a caption band, played at `speed` x."""
    run(["-i", str(mp4), "-i", str(overlay_png), "-filter_complex",
         f"[0:v]setpts=PTS/{speed},fps={FPS},scale=1760:-2,pad={W}:{H}:(ow-iw)/2:170:color=0x0d1117[v];"
         f"[v][1:v]overlay=0:0,fade=t=in:st=0:d=0.4"] + ENC + [str(out)])


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="demo2_"))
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

    def add_policy(name, mp4, cap, sub, speed):
        p = tmp / f"{name}.png"; policy_overlay(cap, sub, p)
        o = tmp / f"{name}.mp4"; seg_policy(mp4, p, speed, o); segs.append(o)

    add_card("01_title", [("CAD to Policy", 110, True, FG, 30),
                          ("Robot fingers that forgive imprecise AI, proven in simulation", 46, False, ACCENT, 60),
                          ("NEVO DESIGNS  |  Cyberwave Builders Program, Cohort 3, Simulation Track", 32, False, MUTED, 0)], 4.5)
    add_card("02_problem", [("The problem", 70, True, ACCENT, 50),
                            ("Learned robot policies do not grasp where they should.", 48, False, FG, 25),
                            ("In this study both AI policies grasp about 13 mm beyond a perfect grasp,", 48, False, FG, 20),
                            ("and with stock SO-101 fingers about half of those grasps fail.", 48, True, FG, 0)], 6.5)
    add_card("03_idea", [("The idea", 70, True, ACCENT, 50),
                         ("Instead of only training a better policy,", 48, False, FG, 20),
                         ("design fingertips that tolerate the error, then measure the gain.", 48, False, FG, 0)], 4.5)
    cad = MEDIA / "cad"
    add_still("04_cad_tri", cad / "gripper_wg2_trimetric_hd.png", "WG2 bolt-on finger shoes, designed in SolidWorks", 3.5,
              "Native feature tree: lofted pocket from the real finger's measured sections")
    add_still("05_cad_top", cad / "gripper_wg2_top_hd.png", "Flat 38 mm contact face, TPU pad recess, M3 set screw", 3.5,
              "25 g and 18 g in PLA; arm, servos and firmware unchanged")
    add_still("06_cad_iso", cad / "gripper_wg2_dimetric_hd.png", "Slides over the stock fingers, fully reversible", 3)
    add_card("07_plan", [("Three levels of evidence", 66, True, ACCENT, 50),
                         ("1   Scripted C++ benchmark on MuJoCo: 300 trials per condition", 44, False, FG, 22),
                         ("2   Learned visuomotor policy (ACT): 5 training seeds, unseen test placements", 44, False, FG, 22),
                         ("3   Robustness: exact SolidWorks contacts, a second object, more data", 44, False, FG, 0)], 6)
    add_clip("08_bench", MEDIA / "sim" / "trial9" / "side_by_side.mp4", "Scripted benchmark: same cylinder, same 11.6 mm aiming error",
             "Simulation, half speed")
    add_still("09_dose", CH / "act_dose_response_aim_error.png", "Grasp success vs aiming error", 7,
              "WG2 ahead from 5 mm error up, with both contact models and both shapes (300 trials per point)")
    add_card("10_policy_method", [("Does it hold with a learned policy?", 62, True, ACCENT, 45),
                                  ("Same scripted expert, same training, same test: only the fingertips differ.", 42, False, FG, 22),
                                  ("ACT policy on cameras + joint angles, 1,000 demos per gripper, 5 training seeds.", 42, False, FG, 22),
                                  ("Tested on 100 placements it never saw; checkpoint chosen on a separate validation set.", 42, False, FG, 0)], 7)
    add_policy("11_policy_clip", ROOT / "renders" / "evidence" / "cylinder_1000demos_40k" / "seed4_stock_vs_wg2.mp4",
               "Trained policies on the same unseen placements",
               "Five placements, including one where only stock lifts: losses are shown too (1.5x speed)", 1.5)
    add_still("12_results", CH / "act_policy_5seeds_1000demos.png", "WG2 82.8%  vs  stock 48.0%, WG2 higher in all 5 seeds", 8,
              "95% CI of the gain +24 to +45 points; same aiming error, WG2 still holds the object")
    add_still("13_failures", CH / "act_failure_classes_all_studies.png", "Why: stock fingers knock the object away with one finger", 7.5,
              "Every test episode classified from the contact log")
    add_card("14_data", [("More data fixed the aim, not the geometry", 60, True, ACCENT, 45),
                         ("300 to 1,000 demos:  WG2  70.8%  to  82.8%,   stock  44.8%  to  48.0%", 46, True, FG, 25),
                         ("Stock clean misses fell (17% to 7%); one-finger knocks did not (27% to 30%).", 42, False, FG, 20),
                         ("The fingertip shape removes the failure that more training cannot.", 42, False, MUTED, 0)], 7)
    add_still("15_a2", CH / "act_a2_contact_model_check.png", "Not a physics artefact: re-tested with the exact SolidWorks geometry", 7,
              "Same policies, pixel-identical camera images, mesh contacts: gain unchanged, 5/5 seeds")
    add_still("16_summary", CH / "act_summary_all_studies.png", "Four studies, 5 seeds each: WG2 higher in 19 of 20 seed pairs", 6.5,
              "Box with 1,000 demos: 83.8% vs 68.8% (5/5 seeds); smaller gain because stock grips flat faces better")
    add_still("17_val", CH / "act_validation_curves_all_studies.png", "Selection protocol: validation only, never the test set", 5,
              "Every 5k checkpoint scored; final checkpoints reported as well")
    add_card("18_next", [("Next: real-robot validation", 62, True, ACCENT, 45),
                         ("Print the WG2 shoes and fit them to a real SO-101.", 46, False, FG, 22),
                         ("Run 20 + 20 paired grasps, stock vs WG2, pick by pick against the simulation prediction.", 42, False, FG, 22),
                         ("Then train the policy on real demonstrations.", 46, True, FG, 0)], 6.5)
    add_card("19_end", [("CAD to Policy", 90, True, FG, 30),
                        ("Code, CAD, data, every result file:  github.com/nevodesigns/cad-to-policy", 42, True, ACCENT, 50),
                        ("SolidWorks  |  C++ / MuJoCo  |  LeRobot ACT  |  Cyberwave SO-101 twin", 34, False, MUTED, 20),
                        ("SO-101 arm by The Robot Studio", 30, False, MUTED, 0)], 6)

    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s.as_posix()}'\n" for s in segs), encoding="utf-8")
    silent = tmp / "silent.mp4"
    run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(silent)])
    # original synthesised background music (scripts/make_music.py), quiet, faded in/out
    import subprocess
    dur = float(subprocess.run([sys.executable, "-c", f"import imageio_ffmpeg,subprocess,re;"
        f"o=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-i',r'{silent}'],capture_output=True,text=True).stderr;"
        f"h,m,s=re.search(r'Duration: (\\d+):(\\d+):([\\d.]+)',o).groups();print(int(h)*3600+int(m)*60+float(s))"],
        capture_output=True, text=True).stdout)
    wav = tmp / "music.wav"
    subprocess.run([sys.executable, str(Path(__file__).with_name("make_music.py")), str(dur + 1), str(wav)], check=True)
    run(["-i", str(silent), "-i", str(wav), "-filter_complex",
         f"[1:a]volume=0.35,afade=t=out:st={dur - 3:.2f}:d=3[a]", "-map", "0:v", "-map", "[a]",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(OUT)])
    print(OUT)


if __name__ == "__main__":
    main()
