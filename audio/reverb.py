"""Algorithmic hall reverb: a synthesized stereo impulse response (early reflections +
frequency-dependent exponentially decaying diffuse tail), applied by FFT convolution.
No recorded IR is used; every sample of the IR is computed here."""
import numpy as np
from scipy import signal

from common import SR, filt, fade_edges

BANDS = [(20, 250), (250, 1000), (1000, 4000), (4000, 9000), (9000, 20000)]


def make_ir(rt60=2.4, predelay=0.022, length=None, seed=7, hf_damp=0.45, width=1.0):
    """Return stereo IR (n, 2). rt60 is for the mid band; low bands decay a bit longer,
    high bands shorter (hf_damp scales the top-band RT)."""
    rng = np.random.default_rng(seed)
    length = length or rt60 * 1.3
    n = int(length * SR)
    t = np.arange(n) / SR
    rts = [rt60 * 1.2, rt60 * 1.05, rt60, rt60 * (0.5 + hf_damp * 0.6), rt60 * hf_damp]
    ir = np.zeros((n, 2))
    for ch in range(2):
        noise = rng.standard_normal(n)
        tail = np.zeros(n)
        for (lo, hi), rt in zip(BANDS, rts):
            if hi >= SR / 2:
                band = filt(noise, "highpass", lo, 4)
            elif lo <= 20:
                band = filt(noise, "lowpass", hi, 4)
            else:
                band = filt(noise, "bandpass", [lo, hi], 4)
            tail += band * np.exp(-6.91 * t / rt)
        # diffuse onset: tail swells in over ~60 ms after predelay
        onset = np.clip((t - predelay) / 0.06, 0, 1) ** 1.5
        tail *= onset
        # early reflections: sparse taps 8-80 ms after predelay
        er = np.zeros(n)
        k = 14
        times = predelay + np.sort(rng.uniform(0.004, 0.08, k))
        for i, tt in enumerate(times):
            idx = int(tt * SR)
            er[idx] += rng.choice([-1, 1]) * 0.55 * (0.85 ** i)
        er = filt(er, "lowpass", 7000, 2)
        ir[:, ch] = tail * 0.22 + er
    # mid/side width control
    mid = (ir[:, 0] + ir[:, 1]) / 2
    side = (ir[:, 0] - ir[:, 1]) / 2 * width
    ir = np.stack([mid + side, mid - side], axis=1)
    ir = fade_edges(ir, 0.0, 0.05)
    ir /= np.sqrt(np.sum(ir ** 2) / 2)
    return ir


def apply(x, ir, wet=0.3, dry=1.0, hp=180.0):
    """Convolve stereo x (n,2) with stereo IR; returns same-length stereo array.
    The send is high-passed so the low end stays tight."""
    send = filt(x, "highpass", hp, 2) if hp else x
    wl = signal.fftconvolve(send[:, 0], ir[:, 0])[: len(x)]
    wr = signal.fftconvolve(send[:, 1], ir[:, 1])[: len(x)]
    return dry * x + wet * np.stack([wl, wr], axis=1)
