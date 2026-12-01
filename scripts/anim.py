"""Animation toolkit: monotone splines (no overshoot), springs, noise, foot-planting gait, keying."""
import math
import numpy as np


def pchip(t, keys):
    """Monotone cubic through (time, value) keys; value may be scalar or sequence. Flat outside range."""
    ts = np.array([k[0] for k in keys], float)
    vs = np.array([np.atleast_1d(k[1]) for k in keys], float)
    if t <= ts[0]:
        out = vs[0]
    elif t >= ts[-1]:
        out = vs[-1]
    else:
        i = int(np.searchsorted(ts, t) - 1)
        n = len(ts)
        h = np.diff(ts)
        d = np.diff(vs, axis=0) / h[:, None]
        m = np.zeros_like(vs)
        for k in range(1, n - 1):
            a, b = d[k - 1], d[k]
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            same = (a * b) > 0
            m[k] = np.where(same, (w1 + w2) / (w1 / np.where(same, a, 1) + w2 / np.where(same, b, 1)), 0.0)
        # flat ends = eased in/out
        u = (t - ts[i]) / h[i]
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        out = h00 * vs[i] + h10 * h[i] * m[i] + h01 * vs[i + 1] + h11 * h[i] * m[i + 1]
    return float(out[0]) if out.shape == (1,) else out


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def ease5(u):
    u = min(max(u, 0.0), 1.0)
    return u ** 3 * (u * (u * 6 - 15) + 10)


def ramp(t, t0, t1, f=ease):
    return f((t - t0) / (t1 - t0)) if t1 > t0 else float(t >= t0)


def spring(t, t0, freq=3.0, damp=4.0):
    """Impulse response that starts at 0, rises, overshoots and settles: for follow-through/settle."""
    if t < t0:
        return 0.0
    x = t - t0
    return math.exp(-damp * x) * math.sin(2 * math.pi * freq * x)


def settle(t, t0, freq=2.5, damp=5.0):
    """Step that arrives at 1 with a small decaying overshoot."""
    if t < t0:
        return 0.0
    x = t - t0
    return 1 - math.exp(-damp * x) * math.cos(2 * math.pi * freq * x)


class Noise1:
    """Smooth 1D noise (sum of sines with random phases): for breathing, tremble, handheld drift."""

    def __init__(self, seed, n=6, f0=0.2, f1=2.0):
        r = np.random.default_rng(seed)
        self.f = np.exp(r.uniform(math.log(f0), math.log(f1), n))
        self.p = r.uniform(0, 2 * math.pi, n)
        self.a = 1 / np.sqrt(self.f)
        self.a /= np.sqrt((self.a ** 2).sum() / 2)

    def __call__(self, t):
        return float((np.sin(2 * math.pi * self.f * t + self.p) * self.a).sum())


def footfalls(plan):
    """plan: list of (t_lift, t_land, pos_from, pos_to, lift_h). Returns f(t)->(pos, planted_weight)."""
    def f(t):
        pos = np.array(plan[0][2], float)
        for t0, t1, a, b, hgt in plan:
            a, b = np.array(a, float), np.array(b, float)
            if t < t0:
                return pos
            if t <= t1:
                u = (t - t0) / (t1 - t0)
                e = ease(u)
                p = a + (b - a) * e
                p[2] += hgt * math.sin(math.pi * u) ** 1.2
                return p
            pos = b
        return pos
    return f
