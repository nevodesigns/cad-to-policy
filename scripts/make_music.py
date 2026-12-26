"""Original soft ambient background track for the demo video, synthesised from scratch (no samples, no licence issues).

Warm pad chords (Cmaj7 - Am9 - Fmaj7 - G6, 8 s each) with slow attack, a quiet plucked arpeggio, light echo,
gentle fades. Writes 44.1 kHz stereo 16-bit WAV.
Usage: python scripts/make_music.py <seconds> <out.wav>
"""
import sys, wave
import numpy as np

SR = 44100
DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 150
OUT = sys.argv[2] if len(sys.argv) > 2 else "music.wav"
n = int(SR * DUR)
t = np.arange(n) / SR


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


CHORDS = [[48, 55, 59, 64, 67], [45, 52, 55, 59, 64], [41, 48, 52, 57, 64], [43, 50, 55, 59, 64]]  # Cmaj7 Am9 Fmaj7 G6
BAR = 8.0
pad = np.zeros(n); arp = np.zeros(n)
rng = np.random.default_rng(7)
for k in range(int(np.ceil(DUR / BAR)) + 1):
    t0 = k * BAR; ch = CHORDS[k % 4]
    a, b = int(t0 * SR), min(n, int((t0 + BAR + 2.0) * SR))   # 2 s overlap for smooth changes
    if a >= n:
        break
    tt = t[a:b] - t0
    env = np.minimum(1, tt / 2.5) * np.clip((BAR + 2.0 - tt) / 2.5, 0, 1)
    for m in ch:
        f = hz(m)
        for det in (-0.6, 0.0, 0.6):                             # detuned voices = warm chorus
            pad[a:b] += env * np.sin(2 * np.pi * f * (1 + det / 1200) * tt + rng.uniform(0, 6.28)) / 3
    notes = [ch[2] + 12, ch[3] + 12, ch[4] + 12, ch[3] + 12] * 2  # 8 notes per bar
    for j, m in enumerate(notes):
        s0 = int((t0 + j * BAR / 8) * SR); s1 = min(n, s0 + int(1.6 * SR))
        if s0 >= n:
            break
        tt2 = (np.arange(s1 - s0)) / SR
        arp[s0:s1] += np.exp(-tt2 * 3.2) * (np.sin(2 * np.pi * hz(m) * tt2) + 0.3 * np.sin(4 * np.pi * hz(m) * tt2)) * 0.35
# low-pass the pad a little (moving average), echo on the arpeggio
pad = np.convolve(pad, np.ones(24) / 24, mode="same")
d = int(0.375 * SR); echo = arp.copy(); echo[d:] += 0.35 * arp[:-d]; echo[2 * d:] += 0.15 * arp[:-2 * d]
mix_l = 0.55 * pad + 0.45 * echo
mix_r = 0.55 * np.roll(pad, 300) + 0.45 * np.roll(echo, 900)
fade = np.minimum(1, t / 3.0) * np.clip((DUR - t) / 4.0, 0, 1)
st = np.stack([mix_l * fade, mix_r * fade], 1)
st = st / np.max(np.abs(st)) * 0.9
with wave.open(OUT, "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((st * 32767).astype(np.int16).tobytes())
print(OUT)
