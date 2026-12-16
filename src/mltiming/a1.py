"""A1 pairs: regular pairs whose two members each get their own rise time and their own real baseline noise, so the
pair loss charges what a real coincidence charges (pairs.A1Pairs, `pairs: A1`).

A pair is two members made from one training pulse, redrawn every epoch. Each member
  - is delayed by its own random whole number of samples, uniform in 0 .. max delay (as regular pairs);
  - has its rise stretched about its own random pivot on the foot of the edge: below the pivot the pulse is untouched,
    so the label (the difference of the two delays) is exact for the foot; above it time runs s times slower, s the
    rise-time ratio of another training pulse, drawn at random (its rise time over the median one);
  - gets its own baseline segment, cut from the detector's own records.
Reading the foot costs noise jitter and reading higher costs rise-time error, so the pair loss pushes the net to a low
level in between, as a real coincidence does. Independent noise in the two members also makes amplifying the noise
cost loss, which regular pairs cannot see (both members carry the same noise); on the data tried so far the
validation loss then follows the timing, and long training does not turn the CTR back up.

Every setting is measured on the detector's own training singles (a1_settings):
  pivot range   lowest: K x baseline sd (preprocessing.NOISE_SIGMAS, K = 3); highest: DELAY_LEVEL (5 %, the timing
                level where the most-delayed copy's view of the edge ends) or the lowest, if that is higher (the
                max-delay rule, window_from_singles); drawn uniformly per member and epoch
  rise times    each training pulse's rise time from the lowest pivot to the level where the undelayed crop ends
                (preprocessing.crop_end_level, about 30 % with the measured crop), over their median: the stretch
                factors s are drawn from these ratios
  noise         segments of each record's baseline (preprocessing.baseline_end), the NOISY_BASELINES-th percentile
                noisiest baselines left out (pile-up); the baseline must be longer than the crop
  window        the package's (window_from_singles, or the config's)
"""
import numpy as np
import torch

from .preprocessing import DELAY_LEVEL, NOISE_SIGMAS as K_SIGMA, baseline_end, baseline_noise, crop_pulses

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


def a1_settings(x, end_level, ts, threshold=0.1, k_sigma=K_SIGMA, baseline_samples=None):
    """Every singles-derived A1 setting of one detector's training pulses x (N, M), max-normalised, for a crop whose
    undelayed end reaches `end_level` (preprocessing.crop_end_level): sd (baseline noise), pivot_lo, pivot_hi,
    end_level, rise_time_ns (the median rise pivot_lo -> end_level), ratios (each pulse's rise time over the median)
    and ratio_spread (their robust spread, for reference)."""
    x = np.asarray(x, dtype=np.float64)
    sd = baseline_noise(x, ts, threshold, baseline_samples)
    lo, end = k_sigma * sd, end_level
    rt = crossing(x, end, ts) - crossing(x, lo, ts)
    rt = rt[np.isfinite(rt)]
    med = float(np.median(rt))
    ratios = rt / med
    return dict(sd=sd, pivot_lo=lo, pivot_hi=max(DELAY_LEVEL, lo), end_level=end, rise_time_ns=med, ratios=ratios,
                ratio_spread=1.4826 * float(np.median(np.abs(ratios - 1))))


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
        x = np.asarray(x, dtype=np.float32)
        _, edge = crop_pulses(x, threshold, before, after)
        self.lo, self.hi = settings['pivot_lo'], settings['pivot_hi']
        keep = np.isfinite(foot_time(x, self.lo)) & np.isfinite(foot_time(x, self.hi))   # a foot at every pivot level
        x, edge = x[keep], edge[keep]
        t = lambda v, dtype: torch.as_tensor(v, device=device, dtype=dtype)
        self.raw, self.start, self.peak = t(x, torch.float32), t(edge - before, torch.float32), t(x.argmax(1), torch.long)
        self.ratios = t(settings['ratios'], torch.float32)
        self.bank = torch.as_tensor(bank, device=device)
        self.width, self.ts, self.max_delay = before + after, ts, max_delay
        self.dropped, self.device = int((~keep).sum()), device

    def __len__(self):
        return self.raw.shape[0]

    def pivot(self, level):
        """Each pulse's last upward crossing of its own `level` (N,) before its maximum (samples, fractional)."""
        x, n = self.raw, len(self)
        cols = torch.arange(x.shape[1], device=self.device)[None]
        below = (x < level[:, None]) & (cols < self.peak[:, None])
        i = (x.shape[1] - 1 - below.flip(1).float().argmax(1)).clamp(max=x.shape[1] - 2)
        r = torch.arange(n, device=self.device)
        lo, hi = x[r, i], x[r, i + 1]
        return i + (level - lo) / (hi - lo).clamp(min=1e-9)

    def __call__(self, generator=None):
        n, dev = len(self), self.device
        d = torch.round(torch.rand(n, 2, device=dev, generator=generator) * self.max_delay / self.ts) * self.ts
        j = torch.arange(self.width, device=dev, dtype=torch.float32)[None]
        r = torch.arange(n, device=dev)[:, None]
        out = []
        for c in range(2):
            s = self.ratios[torch.randint(0, len(self.ratios), (n,), device=dev, generator=generator)][:, None]
            t = self.start[:, None] + j - d[:, c:c + 1] / self.ts
            level = self.lo + torch.rand(n, device=dev, generator=generator) * (self.hi - self.lo)
            p = self.pivot(level)[:, None]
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
    """What A1 measured on a detector's training pulses x (N, M), on their median edge: the pivot range, where
    the undelayed crop ends, the rise-time ratios and the noise (left); n_pairs pairs of the first draw (right)."""
    median_edge_figure(
        x, settings['pivot_lo'], settings['pivot_hi'],
        f"Pivot range {100 * settings['pivot_lo']:.2f} - {100 * settings['pivot_hi']:.2f} %",
        [(settings['end_level'], f"Undelayed crop end {100 * settings['end_level']:.1f} %")],
        f"rise {100 * settings['pivot_lo']:.2f} -> {100 * settings['end_level']:.1f} %: median "
        f"{settings['rise_time_ns']:.2f} ns; stretch: a random pulse's rise over the median (spread {100 * settings['ratio_spread']:.2f} %)"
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
