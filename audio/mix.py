"""Final mix: score + SFX -> loudness-normalised, true-peak-limited final_mix.wav (48 kHz / 24-bit),
plus stems music.wav and sfx.wav (same gain staging as in the mix, before the bus limiter).

Run:  .venv/bin/python mix.py        (renders score and sfx, then mixes)"""
import numpy as np
import pyloudnorm as pyln
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

import score
import sfx
from common import SR, N, envelope, write

TARGET_LUFS = -15.3
CEILING_DBTP = -1.3


def true_peak(x, os_factor=4):
    up = signal.resample_poly(x, os_factor, 1, axis=0)
    return 20 * np.log10(np.max(np.abs(up)) + 1e-12)


def tp_envelope(x, os_factor=4):
    """Per-sample true-peak magnitude (max over channels of the 4x-oversampled signal)."""
    up = np.abs(signal.resample_poly(x, os_factor, 1, axis=0)).max(axis=1)
    up = up[: len(x) * os_factor].reshape(len(x), os_factor).max(axis=1)
    return up


def limiter(x, ceiling_db=CEILING_DBTP, look_ms=3.0, release_ms=60.0):
    """Look-ahead brickwall limiter on true-peak estimates; smooth gain, no clicks."""
    thr = 10 ** (ceiling_db / 20)
    pk = tp_envelope(x)
    g = np.minimum(1.0, thr / np.maximum(pk, 1e-9))
    L = max(1, int(look_ms * 1e-3 * SR))
    g = minimum_filter1d(g, size=2 * L + 1)
    g = uniform_filter1d(g, size=L)
    # release smoothing (one-pole, only lets gain rise slowly)
    a = np.exp(-1.0 / (release_ms * 1e-3 * SR))
    out = np.empty_like(g)
    cur = 1.0
    for i, gi in enumerate(g):
        cur = gi if gi < cur else a * cur + (1 - a) * gi
        out[i] = cur
    return x * out[:, None]


def biquad(x, kind, f0, gain_db, q=0.8):
    """RBJ peaking / low-shelf biquad applied to stereo x."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    al = np.sin(w0) / (2 * q)
    c = np.cos(w0)
    if kind == "peak":
        b = [1 + al * A, -2 * c, 1 - al * A]
        a = [1 + al / A, -2 * c, 1 - al / A]
    else:  # low shelf
        sq = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * c + sq), 2 * A * ((A - 1) - (A + 1) * c),
             A * ((A + 1) - (A - 1) * c - sq)]
        a = [(A + 1) + (A - 1) * c + sq, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sq]
    return signal.lfilter(np.array(b) / a[0], np.array(a) / a[0], x, axis=0)


def music_eq(x):
    """Music bus: tame the 1-3 kHz honk a little, add warmth/weight below 100 Hz."""
    y = biquad(x, "peak", 2200, -2.5, q=0.7)
    return biquad(y, "shelf", 100, 2.5, q=0.7)


def width(x, k):
    """Mid/side width: k=1 unchanged, k<1 narrower (better mono fold-down)."""
    mid = x.mean(axis=1, keepdims=True)
    return mid + k * (x - mid)


def duck_curve():
    """Music gain automation (linear) so SFX read: dips under the throw whoosh and landing."""
    return envelope(
        [0, 9.10, 9.22, 9.55, 9.80, 10.85, 11.10, 11.17, 11.25, 14.50, 14.58, 14.80,
         17.2, 17.6, 20.5],
        [1, 1.0, 0.70, 0.70, 1.0, 1.00, 0.65, 0.45, 0.45, 1.00, 0.80, 1.00,
         1.0, 0.84, 0.84], N)


def main():
    music = score.render()
    fx = width(sfx.build(), 0.6)
    music = width(music_eq(music), 0.55) * duck_curve()[:, None]
    music_gain = 10 ** (-1.0 / 20)
    fx_gain = 10 ** (0.0 / 20)
    mix = music * music_gain + fx * fx_gain

    meter = pyln.Meter(SR)
    lufs = meter.integrated_loudness(mix)
    g = 10 ** ((TARGET_LUFS - lufs) / 20)
    mix, music, fx = mix * g, music * music_gain * g, fx * fx_gain * g
    final = limiter(mix)
    # final fade 20.0 -> 20.5 s (already in stems, re-applied to be exact) and exact length
    final = final * envelope([0, 20.0, 20.5], [1, 1, 0], N)[:, None]
    final = final[:N]
    print(f"pre-norm LUFS {lufs:.2f}, gain {20*np.log10(g):+.2f} dB")
    print(f"final LUFS {meter.integrated_loudness(final):.2f}, true peak {true_peak(final):.2f} dBTP")
    print(f"music stem TP {true_peak(music):.2f} dBTP, sfx stem TP {true_peak(fx):.2f} dBTP")
    write("final_mix.wav", final)
    write("music.wav", limiter(music))
    write("sfx.wav", limiter(fx))


if __name__ == "__main__":
    main()
