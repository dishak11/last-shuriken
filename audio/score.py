"""Original orchestral score for "The Last Shuriken" (20.5 s), rendered from VSCO 2 CE samples.

Every note below is composed here. Arc:
  0.0-7.6   cold D minor: cello/bass open-fifth drone, solo flute theme (D minor pentatonic) 3.70,
            skeptical bassoon + pizz "hm?" at 6.30
  7.6-11.25 tremolo string build (rising line over a D pedal, timpani roll, stopped-horn tension)
  11.25     hard cut; silence 11.30-11.90
  11.90-    warm D major swell (strings, harp, horn), sparkle 13.5, theme in D major (flute +
            violins) 16.20, IV-V-I cadence landing on the head pat 19.0, ring-out, fade 20.0-20.5
Writes music_raw.wav when run directly; mix.py imports render()."""
import numpy as np

import reverb
import sampler as S
from common import SR, N, add, envelope, write

n = S.n

# ---- instruments (sample directories, matched by substring) ---------------------------------
I = {
    "flute": S.find_dir("Woodwinds/Flute/susvib"),
    "flute_exp": S.find_dir("Woodwinds/Flute/expvib"),
    "bsn_stac": S.find_dir("Woodwinds/Bassoon/stac"),
    "bsn": S.find_dir("Woodwinds/Bassoon/sus"),
    "vln": S.find_dir("Strings/Violin Section/susVib"),
    "vln_trem": S.find_dir("Strings/Violin Section/Trem"),
    "vln_pizz": S.find_dir("Strings/Violin Section/Pizz"),
    "vla": S.find_dir("Strings/Viola Section/susvib"),
    "vla_trem": S.find_dir("Strings/Viola Section/trem"),
    "vc": S.find_dir("Strings/Cello Section/susvib"),
    "vc_trem": S.find_dir("Strings/Cello Section/trem"),
    "vc_pizz": S.find_dir("Strings/Cello Section/pizzT"),
    "cb": S.find_dir("Strings/Solo Contrabass/SusNV"),
    "cb_pizz": S.find_dir("Strings/Solo Contrabass/Pizz"),
    "vc_spic": S.find_dir("Strings/Cello Section/spic"),
    "cb_spic": S.find_dir("Strings/Solo Contrabass/Spic"),
    "harp": S.find_dir("Strings/Harp"),
    "glock": S.find_dir("Percussion/Glock"),
    "horn": S.find_dir("Brass/F Horn/sus"),
    "horn_mute": S.find_dir("Brass/F Horn/mute"),
}

# per-instrument (pan, reverb send, gain)
MIX = {
    "flute": (0.15, 0.40, 0.45), "flute_exp": (0.15, 0.40, 0.45),
    "bsn_stac": (0.25, 0.25, 0.9), "bsn": (0.25, 0.25, 0.8),
    "vln": (-0.45, 0.40, 0.55), "vln_trem": (-0.45, 0.35, 0.5), "vln_pizz": (-0.4, 0.3, 0.6),
    "vla": (0.05, 0.40, 0.5), "vla_trem": (0.05, 0.35, 0.45),
    "vc": (0.35, 0.35, 0.6), "vc_trem": (0.35, 0.30, 0.5), "vc_pizz": (0.35, 0.3, 0.8),
    "cb": (0.45, 0.25, 0.55), "cb_pizz": (0.45, 0.25, 0.8),
    "vc_spic": (0.35, 0.25, 0.8), "cb_spic": (0.45, 0.2, 0.8),
    "harp": (-0.25, 0.45, 0.8), "glock": (0.3, 0.45, 0.35),
    "horn": (-0.15, 0.50, 0.6), "horn_mute": (-0.15, 0.45, 0.45),
    "timp": (0.0, 0.35, 0.7),
}

T_CUT = 11.25
T_SWELL = 11.90


class Bus:
    def __init__(self):
        self.dry = np.zeros((N, 2))
        self.send = np.zeros((N, 2))

    def note(self, inst, pitch, t, dur, vel=0.5, gain=1.0, attack=None, release=0.3, detune=0.0):
        midi = n(pitch) if isinstance(pitch, str) else pitch
        pan, snd, g0 = MIX[inst]
        y = S.play(I[inst], midi, dur, vel=vel, attack=attack, release=release,
                   gain=g0 * gain, detune_cents=detune)
        y = _pan_stereo(y, pan)
        add(self.dry, y, t)
        add(self.send, y * snd, t)

    def chord(self, inst, pitches, t, dur, **kw):
        for i, p in enumerate(pitches):
            self.note(inst, p, t, dur, detune=(i - len(pitches) / 2) * 1.5, **kw)

    def env(self, inst, pitch, t, dur, times, levels, vel=0.5, gain=1.0, release=0.4):
        """Note with a breakpoint amplitude envelope (times relative to note start)."""
        midi = n(pitch) if isinstance(pitch, str) else pitch
        pan, snd, g0 = MIX[inst]
        y = S.play(I[inst], midi, dur, vel=vel, release=release, gain=g0 * gain)
        e = envelope(times, levels, len(y))
        y = _pan_stereo(y * e[:, None], pan)
        add(self.dry, y, t)
        add(self.send, y * snd, t)


def _pan_stereo(y, pan):
    """Balance-pan a stereo sample (keeps its own stereo image)."""
    l = np.cos((pan + 1) * np.pi / 4) * np.sqrt(2)
    r = np.sin((pan + 1) * np.pi / 4) * np.sqrt(2)
    return np.stack([y[:, 0] * min(1, l), y[:, 1] * min(1, r)], axis=1)


# ---- timpani (the recordings are unpitched-labelled; measure their pitch, then retune) -------

def _timp_pitch(x, sr):
    seg = x[int(0.02 * sr): int(0.6 * sr), 0]
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 16))
    f = np.fft.rfftfreq(1 << 16, 1 / sr)
    band = (f > 60) & (f < 220)
    return f[band][np.argmax(sp[band])]


def timp(bus, kind, t, pitch, vel=0.5, dur=1.5, gain=1.0, attack=None):
    import glob
    import os
    files = sorted(glob.glob(os.path.join(S.ROOT, "Percussion", "Timpani",
                                          "Rolls" if kind == "roll" else "", "*.wav")))
    files = [f for f in files if ("Roll" in f) == (kind == "roll")]
    # choose a drum whose measured pitch is closest to the target
    target = 440 * 2 ** ((n(pitch) - 69) / 12)
    best = None
    for f in files:
        x, sr, rms = S.load(f)
        f0 = _timp_pitch(x, sr)
        score_ = abs(np.log2(f0 / target)) + (0 if (("_v5" in f or "_v4" in f) == (vel > 0.6)) else 0.3)
        if best is None or score_ < best[0]:
            best = (score_, f, x, sr, f0)
    _, f, x, sr, f0 = best
    semis = 12 * np.log2(target / f0)
    y = S.repitch(x, sr, semis)
    y = S.extend(y, int(dur * SR))[: int(dur * SR)]
    if attack:
        a = int(attack * SR)
        y = y.copy()
        y[:a] *= (np.linspace(0, 1, a) ** 2)[:, None]
    y = S.fade_edges(y, 0.002, 0.3)
    pan, snd, g0 = MIX["timp"]
    y = y * g0 * gain
    add(bus.dry, y, t)
    add(bus.send, y * snd, t)


# ---- the score -----------------------------------------------------------------------------

def act1_cold(b):
    # low open-fifth drone, D minor, fades in with picture
    b.note("vc", "D2", 0.05, 7.9, vel=0.0, gain=0.9, attack=2.2, release=0.6)
    b.note("vc", "A2", 0.40, 7.6, vel=0.0, gain=0.55, attack=2.4, release=0.6)
    b.note("cb", "D2", 0.10, 7.8, vel=0.0, gain=0.6, attack=2.5, release=0.6)
    b.note("cb", "D1", 0.30, 7.6, vel=0.0, gain=0.5, attack=2.5, release=0.6)
    # cold high violin fifth, very soft, enters with the push-in
    b.note("vln", "A4", 1.6, 4.4, vel=0.0, gain=0.18, attack=1.8, release=1.0)
    b.note("vla", "D4", 1.9, 4.0, vel=0.0, gain=0.16, attack=1.8, release=1.0)
    # solo flute theme, D minor pentatonic (A C D . C A G A)
    theme = [("A4", 3.70, 0.38), ("C5", 4.06, 0.26), ("D5", 4.30, 0.62), ("C5", 4.90, 0.22),
             ("A4", 5.10, 0.26), ("G4", 5.34, 0.32), ("A4", 5.64, 1.05)]
    for i, (p, t, d) in enumerate(theme):
        last = i == len(theme) - 1
        b.note("flute_exp" if last else "flute", p, t, d + 0.06, vel=0.3,
               gain=0.9 if not last else 0.8, attack=0.05, release=0.45 if last else 0.12)
    # "hm?" at 6.30: low pizz + bassoon short-then-lifted question
    # (onsets placed ~35 ms early: the bassoon/pizz recordings speak slightly late)
    b.note("vc_pizz", "D2", 6.265, 0.5, vel=0.6, gain=1.0, release=0.4)
    b.note("bsn_stac", "F2", 6.265, 0.14, vel=0.7, gain=1.0, release=0.12)
    b.note("bsn", "C3", 6.44, 0.36, vel=0.6, gain=0.35, attack=0.03, release=0.2)


def act2_build(b):
    # tremolo build from 7.6, rising line over a D pedal, cresc to the cut at 11.25
    T0, T1 = 7.60, T_CUT + 0.05
    seg = [(7.60, "A4", "F4", "D3"), (8.60, "Bb4", "F4", "D3"), (9.25, "C5", "G4", "Eb3"),
           (10.00, "D5", "A4", "D3"), (10.60, "Eb5", "Bb4", "D3")]
    for i, (t, v1, va, vc) in enumerate(seg):
        t_end = seg[i + 1][0] if i + 1 < len(seg) else T1
        d = t_end - t + 0.08
        lvl0 = 0.22 + 0.78 * (t - T0) / (T1 - T0)
        lvl1 = 0.22 + 0.78 * (t_end - T0) / (T1 - T0)
        ramp = ([0, 0.08 if i else 0.6, d], [0 if i == 0 else lvl0 * 0.9, lvl0, lvl1])
        b.env("vln_trem", v1, t, d, *ramp, vel=1.0, gain=0.8, release=0.06)
        b.env("vln_trem", _oct(v1, -1), t, d, *ramp, vel=1.0,
              gain=0.45, release=0.06)
        b.env("vla_trem", va, t, d, *ramp, vel=1.0, gain=0.8, release=0.06)
        b.env("vc_trem", vc, t, d, *ramp, vel=1.0, gain=0.8, release=0.06)
    b.env("cb", "D2", T0, T1 - T0, [0, 1.5, T1 - T0], [0.4, 0.7, 1.0], vel=0.5, gain=0.9,
          release=0.05)
    # driving low spiccato ostinato from the release, accelerating into the hit
    tt, k = 9.40, 0
    while tt < T_CUT - 0.12:
        p = ["D2", "D3", "D2", "D3", "D2", "Eb3", "D2", "D3"][k % 8]
        acc = 0.55 + 0.45 * (tt - 9.40) / (T_CUT - 9.40)
        b.note("vc_spic", p, tt, 0.10, vel=1.0, gain=0.55 * acc + (0.2 if k % 4 == 0 else 0), release=0.06)
        if k % 2 == 0:
            b.note("cb_spic", "D2", tt, 0.10, vel=1.0, gain=0.35 * acc, release=0.06)
        tt += 0.135 - 0.045 * (tt - 9.40) / (T_CUT - 9.40)
        k += 1
    # timpani: soft hit on the release, roll swelling through the flight
    timp(b, "hit", 9.25, "D2", vel=0.4, dur=1.0, gain=0.5)
    timp(b, "roll", 9.70, "D2", vel=0.8, dur=T1 - 9.70, gain=0.9, attack=1.4)
    # stopped-horn tension in the flight
    b.env("horn_mute", "A3", 10.10, T1 - 10.10, [0, 1.1], [0.2, 1.0], vel=0.6, gain=0.8,
          release=0.05)
    b.env("horn_mute", "Eb4", 10.10, T1 - 10.10, [0, 1.1], [0.2, 1.0], vel=0.6, gain=0.7,
          release=0.05)


def _oct(p, k):
    return n(p) + 12 * k


def act3_warm(b):
    t = T_SWELL
    # D major swell
    b.note("cb", "D2", t, 3.2, vel=0.3, gain=0.9, attack=0.9, release=1.0)
    b.note("cb", "D1", t, 3.2, vel=0.3, gain=0.7, attack=1.0, release=1.0)
    b.note("vc", "D3", t, 3.2, vel=0.4, gain=0.9, attack=1.0, release=1.0)
    b.note("vc", "A2", t, 3.2, vel=0.3, gain=0.6, attack=1.0, release=1.0)
    b.note("vla", "A3", t, 3.2, vel=0.4, gain=0.9, attack=1.1, release=1.0)
    b.note("vla", "F#4", t, 3.2, vel=0.4, gain=0.7, attack=1.1, release=1.0)
    b.note("vln", "A4", t, 3.2, vel=0.4, gain=0.8, attack=1.2, release=1.0)
    b.note("vln", "D5", t, 3.2, vel=0.4, gain=0.6, attack=1.3, release=1.0)
    # harp: low D then rising arpeggio as the light sweeps
    for i, p in enumerate(["D2", "A2", "D3", "F#3", "A3", "D4", "F#4", "A4"]):
        b.note("harp", p, t + 0.02 + i * 0.075, 1.8, vel=0.5, gain=0.7, release=1.0)
    # horn call
    for p, tt, d in [("A3", 12.30, 0.45), ("D4", 12.78, 0.42), ("E4", 13.22, 0.28),
                     ("F#4", 13.50, 1.3)]:
        b.note("horn", p, tt, d, vel=0.4, gain=0.6, attack=0.06, release=0.35)
    # 13.5 sparkle: harp gliss (D major pentatonic) + glock twinkles
    gl = ["D4", "E4", "F#4", "A4", "B4", "D5", "E5", "F#5", "A5", "B5", "D6"]
    for i, p in enumerate(gl):
        b.note("harp", p, 13.36 + i * 0.026, 1.4, vel=0.4, gain=0.45, release=0.9)
    for p, tt in [("A5", 13.50), ("D6", 13.62), ("F#6", 13.74), ("A6", 13.86)]:
        b.note("glock", p, tt, 1.0, vel=0.5, gain=0.9, release=0.8)
    # 14.0 jump: pizz pops up; 14.60 landing: low pizz
    b.note("vln_pizz", "A4", 14.00, 0.4, vel=0.5, gain=0.8)
    b.note("vln_pizz", "D5", 14.14, 0.4, vel=0.5, gain=0.8)
    b.note("vln_pizz", "F#5", 14.28, 0.4, vel=0.5, gain=0.7)
    b.note("vc_pizz", "D2", 14.60, 0.6, vel=0.5, gain=0.9)
    b.note("cb_pizz", "D2", 14.60, 0.6, vel=0.5, gain=0.7)
    # 15.0 soft G major (IV) pad under the master's "hmph"
    for inst, p, g in [("vc", "B2", 0.7), ("vla", "D4", 0.6), ("vln", "G4", 0.6), ("vln", "B4", 0.45)]:
        b.note(inst, p, 14.95, 1.4, vel=0.2, gain=g, attack=0.5, release=0.5)
    b.note("bsn_stac", "A2", 15.30, 0.14, vel=0.3, gain=0.9, release=0.1)
    b.note("bsn", "D2", 15.46, 0.32, vel=0.2, gain=0.8, attack=0.02, release=0.2)


def act4_theme_and_cadence(b):
    # theme in D major (major pentatonic): flute + violins in unison
    mel = [("A4", 16.20, 0.30), ("B4", 16.50, 0.25), ("D5", 16.75, 0.70), ("B4", 17.45, 0.20),
           ("A4", 17.65, 0.25), ("F#4", 17.90, 0.30), ("A4", 18.20, 0.35), ("C#5", 18.55, 0.20),
           ("E5", 18.75, 0.25), ("D5", 19.00, 1.50)]
    for i, (p, t, d) in enumerate(mel):
        t -= 0.06
        last = i == len(mel) - 1
        b.note("flute_exp" if last else "flute", p, t, d + 0.05, vel=0.5, gain=0.95,
               attack=0.02, release=0.6 if last else 0.1)
        b.note("vln", p, t, d + 0.05, vel=0.3, gain=0.45, attack=0.08,
               release=0.7 if last else 0.15)
    # harmony: D (16.2) - Bm (16.75) - G (17.5, gust) - A7 (18.2) - D (19.0)
    prog = [(16.20, ["D3", "A3", "F#4"], "D2"), (16.75, ["B2", "F#3", "D4"], "B1"),
            (17.50, ["G2", "D3", "B3", "G4"], "G1"), (18.20, ["A2", "E3", "C#4", "G4"], "A1")]
    for i, (t, ch, bass) in enumerate(prog):
        d = (prog[i + 1][0] if i + 1 < len(prog) else 19.0) - t + 0.12
        sw = 0.35 + 0.15 * i
        b.note("cb", bass, t, d, vel=sw, gain=0.8, attack=0.15, release=0.25)
        b.note("vc", ch[0], t, d, vel=sw, gain=0.8, attack=0.15, release=0.25)
        for p in ch[1:]:
            b.note("vla", p, t, d, vel=sw, gain=0.55, attack=0.18, release=0.25)
    # horn counter-line into the cadence
    for p, tt, d in [("B3", 17.50, 0.45), ("D4", 17.95, 0.3), ("C#4", 18.20, 0.75)]:
        b.note("horn", p, tt, d, vel=0.5, gain=0.75, attack=0.05, release=0.25)
    # timpani swell into the tonic, soft hit on the pat
    timp(b, "roll", 18.30, "A1", vel=0.5, dur=0.75, gain=0.5, attack=0.6)
    timp(b, "hit", 19.00, "D2", vel=0.5, dur=1.5, gain=0.55)
    # final D major tutti on the pat (19.0), rings to the end
    t, d = 19.00, 1.5
    b.note("cb", "D2", t, d, vel=0.6, gain=0.9, attack=0.03, release=0.4)
    b.note("cb", "D1", t, d, vel=0.6, gain=0.8, attack=0.03, release=0.4)
    b.note("vc", "D3", t, d, vel=0.6, gain=0.9, attack=0.04, release=0.4)
    b.note("vc", "A2", t, d, vel=0.5, gain=0.6, attack=0.04, release=0.4)
    for p in ["A3", "F#4"]:
        b.note("vla", p, t, d, vel=0.5, gain=0.6, attack=0.05, release=0.4)
    for p in ["A4", "D5", "F#5"]:
        b.note("vln", p, t, d, vel=0.5, gain=0.5, attack=0.06, release=0.4)
    b.note("horn", "D4", t, d, vel=0.5, gain=0.7, attack=0.05, release=0.4)
    b.note("horn", "F#4", t, d, vel=0.5, gain=0.55, attack=0.05, release=0.4)
    for i, p in enumerate(["D2", "A2", "D3", "F#3", "A3", "D4", "F#4", "A4", "D5"]):
        b.note("harp", p, t + i * 0.05, 1.4, vel=0.5, gain=0.6, release=0.3)
    b.note("glock", "D6", 19.02, 1.2, vel=0.3, gain=0.6, release=0.3)
    b.note("glock", "A5", 19.30, 1.0, vel=0.3, gain=0.45, release=0.3)


def render():
    b = Bus()
    act1_cold(b)
    act2_build(b)
    act3_warm(b)
    act4_theme_and_cadence(b)
    ir = reverb.make_ir(rt60=2.3, predelay=0.024, seed=3, hf_damp=0.45, width=0.6)
    wet = reverb.apply(b.send, ir, wet=1.0, dry=0.0, hp=160)
    out = b.dry + wet
    # hard cut at the THUNK (incl. reverb tail): 11.25 -> silent by 11.27, back at 11.90
    gate = envelope([0, T_CUT - 0.005, T_CUT + 0.02, T_SWELL - 0.01, T_SWELL, 30],
                    [1, 1, 0, 0, 1, 1], N)
    out *= gate[:, None]
    out *= envelope([0, 20.0, 20.5], [1, 1, 0], N)[:, None]
    return out


if __name__ == "__main__":
    x = render()
    write("music_raw.wav", x, "FLOAT")
    print("music peak dBFS", 20 * np.log10(np.max(np.abs(x)) + 1e-12))
