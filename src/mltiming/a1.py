"""A1 pairs: regular pairs whose two members each get their own rise-time stretch and their own real baseline noise,
so the pair loss charges what a real coincidence charges (pairs.A1Pairs, `pairs: A1`).

A pair is two members made from one training pulse, redrawn every epoch. Each member
  - is delayed by its own random whole number of samples, uniform in 0 .. max delay (as regular pairs);
  - has its rise stretched about its own random pivot on the foot of the edge: below the pivot the pulse is untouched,
    so the label (the difference of the two delays) is exact for the foot; above it time runs 1 / s slower, with
    s = 1 + stretch * N(0, 1), clamped to STRETCH_CLAMP;
  - gets its own baseline segment, cut from the detector's own records.
Reading the foot costs noise jitter and reading higher costs stretch error, so the pair loss pushes the net to a low
level in between, as a real coincidence does. Independent noise in the two members also makes amplifying the noise
cost loss, which regular pairs cannot see (both members carry the same noise); on the data tried so far the
validation loss then follows the timing, and long training does not turn the CTR back up.

Every setting is measured on the detector's own training singles (a1_settings):
  pivot range   lowest: K x baseline sd (preprocessing.NOISE_SIGMAS, K = 3); highest: DELAY_LEVEL (5 %, the timing
                level where the most-delayed copy's view of the edge ends) or the lowest, if that is higher (the
                max-delay rule, window_from_singles); drawn uniformly per member and epoch
  stretch       robust relative spread of the rise time from the lowest pivot to the level the crop reaches
                (visible_stretch, raw)
  noise         segments of each record's baseline (preprocessing.baseline_end), the NOISY_BASELINES-th percentile
                noisiest baselines left out (pile-up); the baseline must be longer than the crop
  window        the package's (window_from_singles, or the config's)
"""
import numpy as np
import torch

from .preprocessing import DELAY_LEVEL, NOISE_SIGMAS as K_SIGMA, baseline_end, baseline_noise, crop_pulses, threshold_crossing

STRETCH_CLAMP = (0.8, 1.2)     # stretch factors are clamped to this range
PIVOT_GRID = 9                 # pivot crossings are interpolated between this many levels
NOISY_BASELINES = 95           # percentile: baselines above it are left out of the noise bank


# ----------------------------------------------------------------------------------------------------------------------
# Settings from singles
# ----------------------------------------------------------------------------------------------------------------------
def crossing(y, f, ts):
    """Last upward crossing (ns) of f times the 3-point-parabola maximum before the maximum; NaN if none."""
    n, L = y.shape
    im = np.clip(y.argmax(1), 1, L - 2)
    r = np.arange(n)
    ym, y0, yp = y[r, im - 1], y[r, im], y[r, im + 1]
    den = ym - 2 * y0 + yp
    th = f * np.where(den < 0, y0 - 0.125 * (yp - ym) ** 2 / np.where(den < 0, den, -1), y0)
    below = (y < th[:, None]) & (np.arange(L)[None, :] < im[:, None])
    i = np.clip(L - 1 - np.argmax(below[:, ::-1], 1), 0, L - 2)
    lo, hi = y[r, i], y[r, i + 1]
    good = below.any(1) & (hi > lo)
    return np.where(good, ts * (i + (th - lo) / np.where(good, hi - lo, 1)), np.nan)


def window_level(x, after, delay, ts, threshold=0.1):
    """Edge level the crop reaches: median edge at the mean time visible after the alignment crossing (`threshold`,
    anchor rule as the crops), over pair members with whole-sample delays uniform in [0, delay] ns.
    Returns (level, visible time in ns)."""
    c = threshold_crossing(x, threshold)
    ok = np.isfinite(c)
    x, c = x[ok], c[ok]
    n_ = np.arange(len(x))
    f10 = c - np.floor(c)
    et = np.arange(0, 6, 0.01)                                    # ns after the alignment crossing
    pos = c[:, None] + et[None] / ts
    k = np.floor(pos).astype(int)
    amp = np.median(x[n_[:, None], k] * (1 - (pos - k)) + x[n_[:, None], k + 1] * (pos - k), 0)
    D = np.rint(np.random.default_rng(0).uniform(0, delay, (20, len(f10))) / ts)
    vis = ts * float(np.mean(np.clip(after - 1 - f10 - D, 0, None)))
    return float(np.interp(vis, et, amp)), vis


def visible_stretch(x, lo, hi, sd, ts):
    """Robust relative spread of the rise time lo -> hi (fractions of the maximum): raw, and with the baseline-noise
    jitter of both crossings removed (reference only). Returns a dict."""
    lv = np.linspace(lo * 0.8, hi * 1.2, 41)                      # median-edge slope at both ends
    tm = np.array([np.nanmedian(crossing(x, f, ts)) for f in lv])
    sl = np.gradient(lv, tm)
    s_lo, s_hi = np.interp(lo, lv, sl), np.interp(hi, lv, sl)
    rt = crossing(x, hi, ts) - crossing(x, lo, ts)
    rt = rt[np.isfinite(rt)]
    med = float(np.median(rt))
    rob = 1.4826 * float(np.median(np.abs(rt - med)))
    var_n = sd ** 2 / s_lo ** 2 + sd ** 2 / s_hi ** 2
    return dict(lo=lo, hi=hi, median_ns=med, raw=rob / med, noise_ns=float(np.sqrt(var_n)),
                corrected=float(np.sqrt(max(rob ** 2 - var_n, 0))) / med, n=int(len(rt)))


def a1_settings(x, after, delay, ts, threshold=0.1, k_sigma=K_SIGMA, baseline_samples=None):
    """Every singles-derived A1 setting of one detector's training pulses x (N, M), max-normalised, for a crop of
    `after` samples from the edge sample and delays up to `delay` ns."""
    sd = baseline_noise(x, ts, threshold, baseline_samples)
    hi, vis = window_level(x, after, delay, ts, threshold)
    st = visible_stretch(x, k_sigma * sd, hi, sd, ts)
    return dict(sd=sd, pivot_lo=k_sigma * sd, pivot_hi=max(DELAY_LEVEL, k_sigma * sd), window_level=hi, visible_ns=vis,
                stretch=st['raw'], stretch_info=st)


# ----------------------------------------------------------------------------------------------------------------------
# The generator
# ----------------------------------------------------------------------------------------------------------------------
def foot_time(x, th):
    """Last upward crossing of th before the maximum (samples, fractional); NaN if the pulse never is below th."""
    n, m = x.shape
    im = x.argmax(1)
    below = (x < th) & (np.arange(m)[None] < im[:, None])
    i = np.minimum(m - 1 - np.argmax(below[:, ::-1], 1), m - 2)
    r = np.arange(n)
    lo, hi = x[r, i], x[r, i + 1]
    return np.where(below.any(1), i + (th - lo) / np.maximum(hi - lo, 1e-9), np.nan)


def noise_bank(x, width, ts, threshold, rng, n_seg=200000, baseline_samples=None):
    """n_seg real baseline segments of `width` samples (mean removed per pulse) from the package's baseline region,
    leaving out the NOISY_BASELINES-th percentile and above (pile-up, distorted baselines)."""
    end = baseline_end(x, ts, threshold, baseline_samples)
    if end <= width:
        raise ValueError(f'The baseline before the edges ({end} samples) is not longer than the crop ({width}): A1 '
                         'cuts its noise segments from it; record more baseline.')
    base = x[:, :end] - x[:, :end].mean(1, keepdims=True)
    s = base.std(1)
    ok = np.where(s < np.percentile(s, NOISY_BASELINES))[0]
    pi = rng.choice(ok, n_seg)
    st = rng.integers(0, end - width, n_seg)
    return base[pi[:, None], st[:, None] + np.arange(width)].astype(np.float32)


class A1Draws:
    """A1 pairs of one detector's pulses x (N, M): call it for a fresh draw, (pairs (N, W, 2), labels (N,), ns).
    Draws from torch's random state (the global one, or `generator`)."""

    def __init__(self, x, before, after, ts, max_delay, settings, bank, threshold=0.1, device='cpu'):
        _, edge = crop_pulses(x, threshold, before, after)
        levels = np.linspace(settings['pivot_lo'], settings['pivot_hi'], PIVOT_GRID)
        grid = np.stack([foot_time(x, lv) for lv in levels], 1)
        keep = np.isfinite(grid).all(1)                           # pulses with a foot at every pivot level
        t = lambda v: torch.tensor(v[keep], device=device, dtype=torch.float32)
        self.raw, self.start, self.grid = t(np.asarray(x, dtype=np.float32)), t(edge - before), t(grid)
        self.bank = torch.as_tensor(bank, device=device)
        self.width, self.ts, self.max_delay, self.stretch = before + after, ts, max_delay, settings['stretch']
        self.dropped, self.device = int((~keep).sum()), device

    def __len__(self):
        return self.raw.shape[0]

    def pivot(self, n, generator=None):
        g = torch.rand(n, device=self.device, generator=generator) * (self.grid.shape[1] - 1)
        k = g.floor().long().clamp(max=self.grid.shape[1] - 2)
        w = g - k
        r = torch.arange(n, device=self.device)
        return (self.grid[r, k] * (1 - w) + self.grid[r, k + 1] * w)[:, None]

    def __call__(self, generator=None):
        n, dev = len(self), self.device
        d = torch.round(torch.rand(n, 2, device=dev, generator=generator) * self.max_delay / self.ts) * self.ts
        j = torch.arange(self.width, device=dev, dtype=torch.float32)[None]
        r = torch.arange(n, device=dev)[:, None]
        out = []
        for c in range(2):
            s = (1 + self.stretch * torch.randn(n, 1, device=dev, generator=generator)).clamp(*STRETCH_CLAMP)
            t = self.start[:, None] + j - d[:, c:c + 1] / self.ts
            p = self.pivot(n, generator)
            u = torch.where(t > p, p + (t - p) / s, t)
            i0 = u.floor().long().clamp(0, self.raw.shape[1] - 2)
            f = u - i0
            x = self.raw[r, i0] * (1 - f) + self.raw[r, i0 + 1] * f
            out.append(x + self.bank[torch.randint(0, self.bank.shape[0], (n,), device=dev, generator=generator)])
        return torch.stack(out, -1), d[:, 0] - d[:, 1]


# ----------------------------------------------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------------------------------------------
def plot_a1(x, settings, pairs, labels, before, ts, threshold, name, path, n_pairs=4):
    """What A1 measured on a detector's training pulses x (N, M), on their median edge: the pivot range, the level
    the crop reaches, the stretch and the noise (left); n_pairs pairs of the first draw (right)."""
    median_edge_figure(
        x, settings['pivot_lo'], settings['pivot_hi'],
        f"Pivot range {100 * settings['pivot_lo']:.2f} - {100 * settings['pivot_hi']:.2f} %",
        [(settings['window_level'], f"Crop end, mean over the delays {100 * settings['window_level']:.1f} %")],
        f"rise {100 * settings['pivot_lo']:.2f} -> {100 * settings['window_level']:.1f} %: "
        f"{settings['stretch_info']['median_ns']:.2f} ns, stretched by sd {100 * settings['stretch']:.2f} %"
        f"\nbaseline noise sd {100 * settings['sd']:.2f} %", pairs, labels, before, ts, threshold,
        f'{name}: A1 settings', 'A1 pairs of the first draw (member 0 solid, 1 dashed)', path, n_pairs)


def median_edge_figure(x, band_lo, band_hi, band_label, lines, text, pairs, labels, before, ts, threshold, title,
                       pairs_title, path, n_pairs=4):
    """Left: the median edge of pulses x (N, M) with a band of levels (band_lo .. band_hi), dashed `lines` [(level,
    label)], the threshold and `text`; right: n_pairs pairs of a draw. Draws no random numbers."""
    from matplotlib.figure import Figure
    x = np.asarray(x[:2000], np.float64)
    edge = crop_pulses(x, threshold, before, 1)[1]
    k = np.arange(-(before + 5), 25)
    idx = edge[:, None] + k[None]
    ok = (idx >= 0).all(1) & (idx < x.shape[1]).all(1)
    med = np.median(np.take_along_axis(x[ok], idx[ok], 1), 0)
    fig = Figure(figsize=(13, 4.5))
    a, b = fig.subplots(1, 2)
    a.plot(k * ts, med, color='k', lw=1.5, label='Median pulse')
    a.axhspan(band_lo, band_hi, color='C2', alpha=0.3, label=band_label)
    for level, label in lines:
        a.axhline(level, color='C1', ls='--', lw=1, label=label)
    a.axhline(threshold, color='gray', ls=':', lw=1, label=f'Threshold {100 * threshold:g} %')
    a.text(0.02, 0.97, text, transform=a.transAxes, va='top', fontsize=8)
    top = min(1.05, 2 * max([band_hi, threshold] + [lv for lv, _ in lines]) + 0.1)
    end = k[min(len(k) - 1, int(np.argmax(med > top)) + 2)] if (med > top).any() else k[-1]
    a.set(xlabel='Time from the edge sample (ns)', ylabel='Fraction of the maximum', title=title,
          ylim=(-0.02, top), xlim=(k[0] * ts, end * ts))
    a.grid(True, alpha=0.3)
    a.legend(fontsize=8, loc='lower right')
    t = (np.arange(pairs.shape[1]) - before) * ts
    for i in range(min(n_pairs, len(pairs))):
        b.plot(t, pairs[i, :, 0], '.-', color=f'C{i}', label=f'd0 - d1 = {labels[i]:.2f} ns')
        b.plot(t, pairs[i, :, 1], '.--', color=f'C{i}')
    b.set(xlabel='Crop time (ns)', ylabel='Fraction of the maximum', title=pairs_title)
    b.grid(True, alpha=0.3)
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
