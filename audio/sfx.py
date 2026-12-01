"""Synthesized sound effects for The Last Shuriken. Every sample is computed here
(noise shaping, filters, modal synthesis, granular crackle). Writes sfx.wav (stereo)."""
import numpy as np

from common import (SR, N, add, db, envelope, fade_edges, filt, smooth_noise,
                    stereo_buf, tv_bandpass, tv_lowpass, write)
import reverb

RNG = np.random.default_rng(20261201)

# ---- cue times (seconds) from STORY.md -------------------------------------------
T_BIRD = (1.55, 2.95)
T_TINK = 4.60
T_SWISH = (8.20, 8.72)
T_RELEASE = 9.25
T_FLIGHT = (9.40, 11.25)
T_HIT = 11.25
T_JUMP = 14.00
T_LAND = 14.60
T_HMPH = 15.30
T_GUST = 17.50
T_PATS = (19.00, 19.20)


def pink(n, rng=RNG):
    """Pink-ish noise via FFT shaping."""
    w = rng.standard_normal(n)
    f = np.fft.rfft(w)
    k = np.arange(len(f))
    k[0] = 1
    f /= np.sqrt(k)
    x = np.fft.irfft(f, n)
    return x / np.std(x)


def modal(freqs, decays, amps, dur, exc=None, rng=RNG):
    """Sum of exponentially decaying sinusoids (modal synthesis), optional excitation."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for f, d, a in zip(freqs, decays, amps):
        ph = rng.uniform(0, 2 * np.pi)
        y += a * np.sin(2 * np.pi * f * t + ph) * np.exp(-t / d)
    if exc is not None:
        from scipy import signal
        y = signal.fftconvolve(exc, y)[:n]
    return y


def crackle(n, rate, lo, hi, rng=RNG, env=None):
    """Granular crackle: sparse random micro-impulses filtered into a band (straw, fabric, leaves)."""
    x = np.zeros(n)
    count = int(n / SR * rate)
    idx = rng.integers(0, n, count)
    x[idx] = rng.uniform(-1, 1, count) * rng.uniform(0.2, 1.0, count) ** 2
    y = filt(x, "bandpass", [lo, hi], 2)
    if env is not None:
        y *= env
    return y


# ---- individual effects ----------------------------------------------------------------

def wind_bed():
    """Cold mountain wind, stereo, 0-20.5 s with level automation."""
    out = np.zeros((N, 2))
    for ch in range(2):
        rng = np.random.default_rng(100 + ch)
        src = pink(N, rng)
        wob = smooth_noise(N, 0.6, rng)
        fc = 520 * 2 ** (0.9 * wob)  # whistling band wanders 280-1000 Hz
        airy = tv_bandpass(src, fc, q=3.5)
        body = filt(src, "bandpass", [90, 400], 2) * 0.6
        gust = 0.55 + 0.45 * smooth_noise(N, 0.35, rng)
        out[:, ch] = (airy * 0.8 + body) * np.clip(gust, 0.1, 1.2)
    # narrow the bed: keep it mostly centred so it folds to mono cleanly
    mid = out.mean(axis=1, keepdims=True)
    out = mid + 0.45 * (out - mid)
    lvl = envelope(
        [0, 0.8, 7.6, 11.0, 11.25, 11.32, 11.9, 13.0, 17.3, 20.0, 20.5],
        [0, 1.0, 1.0, 0.8, 0.55, 0.22, 0.22, 0.45, 0.45, 0.35, 0.0], N)
    return out * lvl[:, None] * 0.08


def bird_call(rng=RNG):
    """Small distant bird: 3 quick descending-chirp syllables."""
    parts = []
    for i, (f0, f1, d) in enumerate([(3900, 4700, 0.06), (4500, 3400, 0.08), (4200, 3100, 0.11)]):
        n = int(d * SR)
        t = np.arange(n) / SR
        f = np.linspace(f0, f1, n) * (1 + 0.03 * np.sin(2 * np.pi * 38 * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        env = np.sin(np.pi * t / d) ** 1.5
        syl = (np.sin(ph) + 0.15 * np.sin(2 * ph)) * env
        parts.append(syl)
        parts.append(np.zeros(int(rng.uniform(0.04, 0.07) * SR)))
    y = np.concatenate(parts)
    return fade_edges(filt(y, "lowpass", 6000, 2), 0.002, 0.01)


def metal_tink():
    """Steel shuriken edge ticking against a ring/another blade: a tiny bright scrape
    then thin, fast-decaying inharmonic plate modes (short so it reads as a tink, not a bell)."""
    rng = np.random.default_rng(3)
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    exc = rng.standard_normal(n) * np.exp(-t / 0.0006)
    freqs = [3270, 4790, 5930, 7480, 9150, 11400, 13300]
    decays = [0.09, 0.06, 0.05, 0.035, 0.025, 0.018, 0.012]
    amps = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2]
    ring = modal(freqs, decays, amps, 0.35, rng=rng) * np.minimum(1, t / 0.0004)
    scrape = filt(rng.standard_normal(n), "highpass", 3000, 2) * np.exp(-t / 0.008)
    y = ring / np.max(np.abs(ring)) + 0.5 * exc + 0.35 * scrape
    return fade_edges(y / np.max(np.abs(y)), 0.0003, 0.05)


def cloth_creak(dur=0.32):
    """Leather/cloth grip tightening: stick-slip micro impulses into a low-mid band."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    tt = 0.0
    while tt < dur:
        x[int(tt * SR)] = RNG.uniform(0.5, 1.0)
        tt += 1 / RNG.uniform(55, 95)
    y = filt(x, "bandpass", [500, 2200], 2) + 0.4 * filt(RNG.standard_normal(n), "bandpass", [900, 3000], 2) * 0.05
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.8
    return fade_edges(y * env / np.max(np.abs(y * env)), 0.003, 0.02)


def cloth_swish(dur=0.42, f0=700, f1=2600, peak=0.6):
    """Fabric swish: band-swept noise with fabric crackle."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    u = t / dur
    fc = f0 + (f1 - f0) * np.where(u < peak, u / peak, 1 - (u - peak) / (1 - peak) * 0.6)
    noise = RNG.standard_normal(n)
    y = tv_bandpass(noise, fc, q=1.4)
    y += crackle(n, 900, 1500, 6000) * 2.5
    env = np.where(u < peak, (u / peak) ** 2, np.exp(-(u - peak) / (1 - peak) * 4))
    y *= env
    return fade_edges(y / np.max(np.abs(y)), 0.004, 0.03)


def big_whoosh():
    """Throw whoosh: fast attack from 9.25, bright apex ~70 ms later, airy tail. Stereo L->R."""
    dur = 0.62
    n = int(dur * SR)
    t = np.arange(n) / SR
    apex = 0.075
    fc = np.where(t < apex, 500 + 2300 * (t / apex), 2800 * np.exp(-(t - apex) / 0.18) + 450)
    y = np.zeros((n, 2))
    for ch in range(2):
        noise = RNG.standard_normal(n)
        y[:, ch] = tv_bandpass(noise, fc, q=1.1) + 0.5 * tv_lowpass(noise, fc * 0.6) * 0.5
    env = np.where(t < apex, (t / apex) ** 1.6, np.exp(-(t - apex) / 0.14))
    y *= env[:, None]
    panp = np.clip((t - 0.0) / 0.4, 0, 1)
    y[:, 0] *= np.cos(panp * np.pi / 2 * 0.7 + 0.3)
    y[:, 1] *= np.sin(panp * np.pi / 2 * 0.7 + 0.3)
    return fade_edges(y / np.max(np.abs(y)), 0.001, 0.05)


def spin_whirr(t0, t1):
    """Spinning shuriken: rhythmic whoosh pulses (each blade pass is a tiny swish) through a
    pulsing band of noise, with Doppler on pulse rate and band centre, crescendo into the hit."""
    dur = t1 - t0
    n = int(dur * SR)
    t = np.arange(n) / SR
    c = 343.0
    v_r = 20 * np.sin(np.pi * t / dur - 0.3)  # + approaching, - receding (m/s)
    dop = c / (c - v_r)
    ph = 2 * np.pi * np.cumsum(16.0 * dop) / SR
    pulse = (0.5 + 0.5 * np.cos(ph)) ** 4
    fc = 1200 * dop * (0.8 + 0.5 * pulse)
    stereo = np.zeros((n, 2))
    for ch in range(2):
        y = tv_bandpass(RNG.standard_normal(n), fc, q=1.2) * (0.15 + pulse)
        stereo[:, ch] = y
    lvl = np.clip(t / 0.15, 0, 1) * (0.5 + 0.5 * (t / dur) ** 1.5)
    pan = np.sin(np.pi * t / dur * 1.5) * 0.4
    mid = (stereo[:, 0] * 0.8 + stereo[:, 1] * 0.2) * lvl
    stereo[:, 0] = mid * np.cos((pan + 1) * np.pi / 4)
    stereo[:, 1] = mid * np.sin((pan + 1) * np.pi / 4)
    # dips over the last 80 ms (a tiny 'suck' before impact) so the hit stands out
    return fade_edges(stereo / np.max(np.abs(stereo)), 0.02, 0.08)


def _reso_bank(exc, freqs, q, amps):
    from scipy import signal
    y = np.zeros_like(exc)
    for f, a in zip(freqs, amps):
        b, aa = signal.iirpeak(f, q, fs=SR)
        y += a * signal.lfilter(b, aa, exc)
    return y


def thunk():
    """Steel shuriken burying into a straw-wrapped wooden target. Dense wood-body modes
    (resonator bank excited by a 2.5 ms noise burst) + low post/target body (low-Q resonators,
    no pitched sweep, so it reads as an impact rather than a kick) + short straw crunch."""
    rng = np.random.default_rng(1)
    dur = 0.8
    n = int(dur * SR)
    t = np.arange(n) / SR
    exc = filt(rng.standard_normal(n) * np.exp(-t / 0.0025), "lowpass", 3500, 2)
    f_hi = np.sort(np.exp(rng.uniform(np.log(300), np.log(2200), 18)))
    hi = _reso_bank(exc, f_hi, 14, (f_hi / 300) ** -0.4 * rng.uniform(0.5, 1, 18))
    lo_exc = filt(rng.standard_normal(n) * np.exp(-t / 0.006), "lowpass", 400, 2)
    lo = _reso_bank(lo_exc, [55, 88, 123, 167, 214], 2, [0.9, 1, 0.8, 0.6, 0.4])
    straw = filt(rng.standard_normal(n), "bandpass", [500, 4000], 2) * np.exp(-t / 0.012)
    straw += crackle(n, 2500, 1500, 7000, rng=rng, env=np.exp(-t / 0.05)) * 2
    y = 0.7 * hi / np.max(np.abs(hi)) + 1.4 * lo / np.max(np.abs(lo)) + 0.06 * straw
    return fade_edges(y / np.max(np.abs(y)), 0.0, 0.08)


def straw_rustle(dur=0.75):
    """Straw puffs and target wobble settling (granular crackle with ~5 Hz wobble)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.exp(-t / 0.28) * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 5.2 * t)))
    y = crackle(n, 1800, 1500, 7500, env=env) * 3
    y += filt(RNG.standard_normal(n), "bandpass", [2000, 6000], 2) * env * 0.08
    creak = cloth_creak(0.22) * 0.3
    y[int(0.12 * SR):int(0.12 * SR) + len(creak)] += filt(creak, "lowpass", 900, 2)
    return fade_edges(y / np.max(np.abs(y)), 0.005, 0.1)


def landing_thump():
    """Small split-toe boots landing on packed earth and grass: noisy low body (low-Q
    resonators, no pitched sweep), dull scuff, a little grass grit, second foot 35 ms later."""
    rng = np.random.default_rng(5)
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    exc = filt(rng.standard_normal(n) * np.exp(-t / 0.015), "lowpass", 500, 2)
    body = _reso_bank(exc, [70, 105, 160, 240], 1.2, [1, 0.8, 0.5, 0.35])
    body /= np.max(np.abs(body))
    scuff = filt(rng.standard_normal(n), "bandpass", [200, 900], 2) * np.exp(-t / 0.05)
    scuff /= np.max(np.abs(scuff))
    grit = crackle(n, 800, 800, 3000, rng=rng, env=np.exp(-t / 0.08))
    grit /= np.max(np.abs(grit)) + 1e-9
    y = body + 0.5 * scuff + 0.05 * grit
    k = int(0.035 * SR)
    y2 = np.zeros(n)
    y2[k:] = y[: n - k] * 0.6
    out = y + y2
    return fade_edges(out / np.max(np.abs(out)), 0.002, 0.08)


def petal_gust():
    """Big warm wind gust with petals/leaves: swelling band-swept noise and leafy flutter."""
    dur = 3.0
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.zeros((n, 2))
    fc = 380 + 900 * np.exp(-((t - 0.55) / 0.5) ** 2) + 250 * np.sin(2 * np.pi * 0.7 * t) ** 2
    for ch in range(2):
        rng = np.random.default_rng(300 + ch)
        src = pink(n, rng)
        y[:, ch] = tv_bandpass(src, fc * (1 + 0.08 * ch), q=1.3) + 0.4 * filt(src, "bandpass", [120, 500], 2)
        y[:, ch] += crackle(n, 600, 3000, 9000, rng=rng,
                            env=np.exp(-((t - 0.8) / 0.7) ** 2)) * 1.5
    env = np.clip(t / 0.22, 0, 1) ** 1.5 * np.exp(-np.maximum(t - 0.45, 0) / 1.1)
    y *= env[:, None]
    pan = np.clip(t / 1.5, 0, 1)
    y[:, 0] *= 1.1 - 0.5 * pan
    y[:, 1] *= 0.6 + 0.5 * pan
    return fade_edges(y / np.max(np.abs(y)), 0.01, 0.3)


def soft_pat():
    """A small mitt patting a cloth hood."""
    dur = 0.12
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = filt(RNG.standard_normal(n), "bandpass", [180, 1400], 2) * np.exp(-t / 0.018)
    y += np.sin(2 * np.pi * 140 * t) * np.exp(-t / 0.025) * 0.5
    return fade_edges(y / np.max(np.abs(y)), 0.0008, 0.03)


# ---- assemble ----------------------------------------------------------------------------

def build():
    dry = stereo_buf()
    send = stereo_buf()  # what goes to the outdoor reverb (extra)

    dry += wind_bed()

    for tb, pan in zip(T_BIRD, (-0.6, -0.45)):
        b = bird_call()
        add(dry, filt(b, "highpass", 2000, 2), tb, db(-36), pan)
        add(send, b, tb, db(-26), pan)

    add(dry, metal_tink(), T_TINK, db(-13), 0.1)
    add(send, metal_tink(), T_TINK, db(-30), 0.1)
    add(dry, cloth_creak(), T_TINK - 0.04, db(-27), -0.1)

    add(dry, cloth_swish(0.45, 600, 2400, 0.22), T_SWISH[0] - 0.03, db(-16), -0.2)
    add(dry, cloth_swish(0.38, 800, 2800, 0.7), T_SWISH[1], db(-21), 0.0)

    wh = big_whoosh()
    add(dry, wh, T_RELEASE - 0.03, db(-11))
    add(send, wh, T_RELEASE - 0.03, db(-22))

    wr = spin_whirr(*T_FLIGHT)
    add(dry, wr, T_FLIGHT[0], db(-14))

    th = thunk()
    add(dry, th, T_HIT, db(-5))
    add(send, th, T_HIT, db(-20))
    add(dry, straw_rustle(), T_HIT + 0.09, db(-31), 0.15)

    add(dry, cloth_swish(0.3, 900, 3200, 0.5), T_JUMP - 0.12, db(-27), 0.1)
    add(dry, landing_thump(), T_LAND, db(-12))
    add(dry, cloth_swish(0.45, 500, 1700, 0.5), T_HMPH - 0.15, db(-29), 0.3)

    g = petal_gust()
    add(dry, g, T_GUST - 0.06, db(-15))
    add(send, g, T_GUST - 0.06, db(-26))

    for tp in T_PATS:
        add(dry, soft_pat(), tp, db(-26), -0.1)

    ir = reverb.make_ir(rt60=1.1, predelay=0.03, seed=11, hf_damp=0.35, width=0.6)
    wet = reverb.apply(send, ir, wet=1.0, dry=0.0, hp=250)
    out = dry + wet
    # gentle end fade 20.0-20.5
    out *= envelope([0, 20.0, 20.5], [1, 1, 0], N)[:, None]
    return out


if __name__ == "__main__":
    x = build()
    write("sfx_raw.wav", x, "FLOAT")
    print("sfx peak dBFS", 20 * np.log10(np.max(np.abs(x))))
