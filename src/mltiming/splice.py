"""Splice pairs: the two members of a pair share a pulse's foot and carry two different real upper edges, plus their
own real baseline noise (pairs.SplicePairs, `pairs: splice`).

A pair is two members made from one pulse A, redrawn every epoch. Each member
  - is delayed by its own random whole number of samples, uniform in 0 .. max delay (as regular pairs);
  - keeps A's samples up to its own junction level J, drawn uniformly in the junction range; from the first sample
    above J's crossing on it takes the upper edge of a donor: another pulse of the same split, shifted so that it
    crosses J where A does, drawn among the pulses whose slope at that level is closest to A's (no kink at the
    junction). The two members' donors differ;
  - gets its own baseline segment, cut from the detector's own records (a1.noise_bank).
Below the junction both members are A, so the label (the difference of the two delays) is exact there. Above it they
are two real edges of the detector, so the upper edge carries no information on the label: the net learns to time
the foot, and how far up the edge the crop reaches matters little. Independent noise in the two members makes
amplifying the noise cost loss, as in A1.

Measured on the detector's own training singles (splice_settings):
  junction range  lowest: K x baseline sd (preprocessing.NOISE_SIGMAS, K = 3); highest: DELAY_LEVEL (5 %) or the
                  lowest, if that is higher: A1's pivot range
  noise           as A1 (a1.noise_bank)
Fixed: DONOR_SHARE, LEVEL_GRID.
"""
import numpy as np
import torch

from .a1 import foot_time, median_edge_figure
from .preprocessing import DELAY_LEVEL, NOISE_SIGMAS as K_SIGMA, baseline_noise, crop_pulses

DONOR_SHARE = 1 / 300          # donors: within +- this share of the pulses in slope rank (50 of 15000), at least 2
LEVEL_GRID = 9                 # slope ranks are taken on this many levels of the junction range


def splice_settings(x, ts, threshold=0.1, k_sigma=K_SIGMA, baseline_samples=None):
    """The splice settings of one detector's training pulses x (N, M), max-normalised."""
    sd = baseline_noise(x, ts, threshold, baseline_samples)
    return dict(sd=sd, junction_lo=k_sigma * sd, junction_hi=max(DELAY_LEVEL, k_sigma * sd))


class SpliceDraws:
    """Splice pairs of one detector's pulses x (N, M): call it for a fresh draw, (pairs (N, W, 2), labels (N,), ns).
    Donors come from x. Draws from torch's random state (the global one, or `generator`)."""

    def __init__(self, x, before, after, ts, max_delay, settings, bank, threshold=0.1, device='cpu'):
        x = np.asarray(x, dtype=np.float32)
        _, edge = crop_pulses(x, threshold, before, after)
        self.lo, self.hi = settings['junction_lo'], settings['junction_hi']
        grid = np.stack([foot_time(x, lv) for lv in np.linspace(self.lo, self.hi, LEVEL_GRID)], 1)
        keep = np.isfinite(grid).all(1)                           # pulses with a foot at every level
        x, edge, grid = x[keep], edge[keep], grid[keep]
        n = len(x)
        self.reach = max(2, int(round(DONOR_SHARE * n)))
        if n < 2 * self.reach + 1:
            raise ValueError(f'Splice pairs need at least {2 * self.reach + 1} pulses with a foot at every junction '
                             f'level (got {n}).')
        i = np.floor(grid).astype(int)
        slope = np.take_along_axis(x, i + 1, 1) - np.take_along_axis(x, i, 1)
        order = np.argsort(slope, 0, kind='stable')               # (n, levels): the pulse at each slope rank
        t = lambda v, dt: torch.as_tensor(v, device=device, dtype=dt)
        self.raw, self.start, self.peak = t(x, torch.float32), t(edge - before, torch.long), t(x.argmax(1), torch.long)
        self.order = t(order, torch.long)
        self.rank = torch.argsort(self.order, 0)                  # the slope rank of each pulse
        self.bank = torch.as_tensor(bank, device=device)
        self.width, self.ts, self.max_delay = before + after, ts, max_delay
        self.dropped, self.device = int((~keep).sum()), device

    def __len__(self):
        return self.raw.shape[0]

    def crossing(self, idx, level):
        """Last upward crossing of level (per row) before the maximum of pulses idx, fractional samples."""
        x = self.raw[idx]
        cols = torch.arange(x.shape[1], device=self.device)[None]
        below = (x < level[:, None]) & (cols < self.peak[idx][:, None])
        i = (x.shape[1] - 1 - below.flip(1).float().argmax(1)).clamp(max=x.shape[1] - 2)
        r = torch.arange(len(idx), device=self.device)
        lo, hi = x[r, i], x[r, i + 1]
        return i + (level - lo) / (hi - lo).clamp(min=1e-9)

    def donors(self, a, g, avoid, generator):
        """A donor for each pulse a: another pulse within +- reach slope ranks at grid level g, never `avoid`."""
        n = len(self)
        rk = self.rank[a, g]
        d = torch.empty_like(a)
        todo = torch.ones_like(a, dtype=torch.bool)
        while todo.any():
            o = torch.randint(1, self.reach + 1, a.shape, device=self.device, generator=generator)
            o = o * (2 * torch.randint(0, 2, a.shape, device=self.device, generator=generator) - 1)
            r2 = rk + o
            r2 = torch.where((r2 < 0) | (r2 >= n), rk - o, r2)
            d = torch.where(todo, self.order[r2, g], d)
            todo = (d == a) | (d == avoid) if avoid is not None else d == a
        return d

    def __call__(self, generator=None):
        n, dev, m = len(self), self.device, self.raw.shape[1]
        a = torch.arange(n, device=dev)
        d = torch.round(torch.rand(n, 2, device=dev, generator=generator) * self.max_delay / self.ts).long()
        j = torch.arange(self.width, device=dev)[None]
        out, prev = [], None
        for c in range(2):
            g = torch.rand(n, device=dev, generator=generator) * (LEVEL_GRID - 1)
            level = self.lo + g / (LEVEL_GRID - 1) * (self.hi - self.lo)
            donor = self.donors(a, g.round().long(), prev, generator)
            pa, pd = self.crossing(a, level), self.crossing(donor, level)
            t = (self.start[:, None] + j - d[:, c:c + 1]).clamp(0, m - 1)
            xa = self.raw[a[:, None], t]
            u = t - pa[:, None] + pd[:, None]                     # donor time that matches A at the junction
            i0 = u.floor().long().clamp(0, m - 2)
            f = u - i0
            xd = self.raw[donor[:, None], i0] * (1 - f) + self.raw[donor[:, None], i0 + 1] * f
            x = torch.where(t > pa[:, None], xd, xa)
            out.append(x + self.bank[torch.randint(0, self.bank.shape[0], (n,), device=dev, generator=generator)])
            prev = donor
        return torch.stack(out, -1), ((d[:, 0] - d[:, 1]) * self.ts).float()


def plot_splice(x, settings, pairs, labels, before, ts, threshold, name, path, n_pairs=4):
    """What splice measured on a detector's training pulses x (N, M), on their median edge: the junction range and
    the noise (left); n_pairs pairs of the first draw (right)."""
    median_edge_figure(x, settings['junction_lo'], settings['junction_hi'],
                       f"Junction range {100 * settings['junction_lo']:.2f} - {100 * settings['junction_hi']:.2f} %",
                       [], f"baseline noise sd {100 * settings['sd']:.2f} %", pairs, labels, before, ts, threshold,
                       f'{name}: splice settings', 'Splice pairs of the first draw (member 0 solid, 1 dashed)', path,
                       n_pairs)
