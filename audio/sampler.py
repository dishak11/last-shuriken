"""Tiny multisample player for VSCO 2 Community Edition (CC0) one-note recordings.

Index all .wav files below samples/vsco2, parse the note name from each filename, group by
instrument directory, and play a note by choosing the nearest recorded pitch (and a dynamic layer),
trimming its pre-roll, repitching by resampling (which also converts to 48 kHz), extending long
sustains with a crossfaded loop, and applying an amplitude envelope with clean fades.
The sample folder is treated as data only; nothing from it is executed."""
import os
import re
from fractions import Fraction
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy import signal

from common import SR, fade_edges

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", "vsco2")
NOTE_RE = re.compile(r"(?<![A-Za-z])([A-Ga-g])(#|b|s|sharp)?(-?\d)(?![0-9])")
PC = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


def note_to_midi(name):
    m = NOTE_RE.search(name)
    if not m:
        return None
    letter, acc, octv = m.group(1).lower(), m.group(2), int(m.group(3))
    pc = PC[letter] + (1 if acc in ("#", "s", "sharp") else -1 if acc == "b" else 0)
    return 12 * (octv + 1) + pc


def n(name):
    """'D4' -> 62, 'F#3' -> 54."""
    return note_to_midi(name)


@lru_cache(maxsize=None)
def index():
    """{instrument_dir_relpath: [(midi, path), ...]}"""
    inst = {}
    for dp, _, fs in os.walk(ROOT):
        if "/.git" in dp:
            continue
        for f in fs:
            if not f.lower().endswith(".wav"):
                continue
            stem = os.path.splitext(f)[0]
            # parse the note from the last tokens of the name (avoid matching words)
            toks = re.split(r"[_\-\s\.]+", stem)
            midi = None
            for tok in reversed(toks):
                if re.fullmatch(r"[A-Ga-g](#|b|s|sharp)?-?\d", tok):
                    midi = note_to_midi(tok)
                    break
            if midi is None:
                continue
            rel = os.path.relpath(dp, ROOT)
            inst.setdefault(rel, []).append((midi, os.path.join(dp, f)))
    return inst


def find_dir(*keys):
    """First instrument directory whose path contains all keys (case-insensitive)."""
    keys = [k.lower() for k in keys]
    hits = [d for d in index() if all(k in d.lower() for k in keys)]
    if not hits:
        raise KeyError(f"no sample dir for {keys}")
    return sorted(hits, key=len)[0]


@lru_cache(maxsize=None)
def load(path):
    x, sr = sf.read(path, always_2d=True, dtype="float64")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    # trim pre-roll: start 4 ms before the first sample above -45 dB re peak
    pk = np.max(np.abs(x)) + 1e-12
    above = np.nonzero(np.max(np.abs(x), axis=1) > pk * 10 ** (-45 / 20))[0]
    s0 = max(0, (above[0] if len(above) else 0) - int(0.004 * sr))
    x = x[s0:]
    rms = float(np.sqrt(np.mean(x[: int(0.5 * sr)] ** 2)))
    return x, sr, rms


@lru_cache(maxsize=None)
def layers(inst_dir, midi):
    """Samples for the nearest recorded pitch, sorted soft -> loud by measured RMS."""
    entries = index()[inst_dir]
    best = min(abs(m - midi) for m, _ in entries)
    cands = [(m, p) for m, p in entries if abs(m - midi) == best]
    # prefer the one at or below (repitch up sounds better than down for short shifts) when tied
    cands.sort(key=lambda mp: (mp[0] > midi, load(mp[1])[2]))
    m0 = cands[0][0]
    same = [(m, p) for m, p in cands if m == m0]
    same.sort(key=lambda mp: load(mp[1])[2])
    return m0, tuple(p for _, p in same)


def repitch(x, sr, semis):
    ratio = (SR / sr) * 2 ** (-semis / 12)
    fr = Fraction(ratio).limit_denominator(400)
    return signal.resample_poly(x, fr.numerator, fr.denominator, axis=0)


def extend(x, need, xfade=0.25):
    """Make x at least `need` samples by crossfade-looping its middle section."""
    if len(x) >= need:
        return x
    xf = int(xfade * SR)
    a, b = int(len(x) * 0.35), int(len(x) * 0.8)
    if b - a < 2 * xf:
        return np.concatenate([x, np.zeros((need - len(x), 2))])
    loop = x[a:b]
    out = x[:b]
    w = np.linspace(0, 1, xf)[:, None]
    while len(out) < need:
        tail = out[-xf:] * (1 - w) + loop[:xf] * w
        out = np.concatenate([out[:-xf], tail, loop[xf:]])
    return out


def play(inst_dir, midi, dur, vel=0.6, attack=None, release=0.25, gain=1.0, detune_cents=0.0):
    """Render one note (stereo, 48 kHz). vel 0..1 picks the dynamic layer; gain scales level.
    attack: optional fade-in seconds (for swells). Returns (n, 2) array whose length = dur + release."""
    m0, paths = layers(inst_dir, midi)
    k = int(round(vel * (len(paths) - 1)))
    x, sr, _ = load(paths[k])
    y = repitch(x, sr, midi - m0 + detune_cents / 100.0)
    need = int((dur + release) * SR)
    y = extend(y, need)[:need]
    if attack:
        a = min(int(attack * SR), len(y))
        y = y.copy()
        y[:a] *= (np.linspace(0, 1, a) ** 1.5)[:, None]
    y = fade_edges(y, 0.002, max(release, 0.01))
    return y * gain
