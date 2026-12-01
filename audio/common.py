"""Shared DSP helpers for The Last Shuriken soundtrack."""
import numpy as np
import soundfile as sf
from scipy import signal

SR = 48000
DUR = 20.5
N = int(round(DUR * SR))  # 984000 samples


def t_axis(n):
    return np.arange(n) / SR


def stereo_buf():
    return np.zeros((N, 2), dtype=np.float64)


def fade_edges(x, fin=0.003, fout=0.003):
    """Raised-cosine fade in/out on a mono or stereo array (returns new array)."""
    y = np.array(x, dtype=np.float64, copy=True)
    n = len(y)
    a = min(int(fin * SR), n // 2)
    b = min(int(fout * SR), n // 2)
    if a > 0:
        w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
        y[:a] = (y[:a].T * w).T
    if b > 0:
        w = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, b))
        y[-b:] = (y[-b:].T * w).T
    return y


def pan_gains(pan):
    """Constant-power pan, pan in [-1, 1]."""
    ang = (pan + 1) * np.pi / 4
    return np.cos(ang), np.sin(ang)


def add(buf, x, t0, gain=1.0, pan=0.0):
    """Mix mono or stereo x into stereo buf starting at time t0 (seconds). Returns buf."""
    s = int(round(t0 * SR))
    if x.ndim == 1:
        gl, gr = pan_gains(pan)
        x2 = np.stack([x * gl, x * gr], axis=1)
    else:
        x2 = x
    if s < 0:
        x2 = x2[-s:]
        s = 0
    e = min(N, s + len(x2))
    if e > s:
        buf[s:e] += gain * x2[: e - s]
    return buf


def db(x):
    return 10 ** (x / 20.0)


def sos(kind, freq, order=2):
    return signal.butter(order, freq, btype=kind, fs=SR, output="sos")


def filt(x, kind, freq, order=2):
    return signal.sosfilt(sos(kind, freq, order), x, axis=0)


def tv_bandpass(x, fc, q=2.0, block=128):
    """Time-varying 2-pole bandpass (fc array per sample) via block-wise biquads with carried state."""
    y = np.zeros_like(x)
    zi = np.zeros(2)
    for i in range(0, len(x), block):
        f = float(np.clip(fc[min(i + block // 2, len(fc) - 1)], 20, SR * 0.45))
        w0 = 2 * np.pi * f / SR
        al = np.sin(w0) / (2 * q)
        b = np.array([al, 0, -al])
        a = np.array([1 + al, -2 * np.cos(w0), 1 - al])
        seg, zi = signal.lfilter(b / a[0], a / a[0], x[i:i + block], zi=zi)
        y[i:i + block] = seg
    return y


def tv_lowpass(x, fc, q=0.707, block=128):
    y = np.zeros_like(x)
    zi = np.zeros(2)
    for i in range(0, len(x), block):
        f = float(np.clip(fc[min(i + block // 2, len(fc) - 1)], 20, SR * 0.45))
        w0 = 2 * np.pi * f / SR
        al = np.sin(w0) / (2 * q)
        c = np.cos(w0)
        b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2])
        a = np.array([1 + al, -2 * c, 1 - al])
        seg, zi = signal.lfilter(b / a[0], a / a[0], x[i:i + block], zi=zi)
        y[i:i + block] = seg
    return y


def envelope(times, values, n):
    """Piecewise-linear envelope sampled at n points; times in seconds from 0."""
    return np.interp(np.arange(n) / SR, times, values)


def smooth_noise(n, rate_hz, rng):
    """Slowly varying random curve in ~[-1, 1] (cubic-interpolated control points)."""
    k = max(4, int(n / SR * rate_hz) + 4)
    pts = rng.uniform(-1, 1, k)
    xs = np.linspace(0, n, k)
    from scipy.interpolate import CubicSpline
    return np.clip(CubicSpline(xs, pts)(np.arange(n)), -1.5, 1.5)


def write(path, x, subtype="PCM_24"):
    sf.write(path, np.clip(x, -1, 1), SR, subtype=subtype)


def peak_db(x):
    return 20 * np.log10(np.max(np.abs(x)) + 1e-12)
