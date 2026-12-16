"""Training pairs: how two pulses with a known time difference are made from one detector's singles.

A pair generator is a subclass of Pairs named by the config's `pairs`. train_model builds one per
model with the crop and the delays, lets it measure what it needs on the training pulses (`fit`), and draws the
training and validation pairs (`draw`): once, or again every epoch if the generator sets `redraw`.

The package's generators (both virtual pairs: made from one detector's singles alone):

  regular  each pulse paired with itself: two copies, each delayed by its own random whole number of samples
           (preprocessing.make_pairs)
  A1       regular pairs whose members also get their own rise time (another training pulse's, above a random pivot
           on the foot) and their own baseline noise, redrawn every epoch, measured on the training singles
           (mltiming.a1)
  splice   regular pairs whose members keep the pulse's foot and take two different real upper edges from other
           pulses, plus their own baseline noise, redrawn every epoch (mltiming.splice)
Inference does not depend on how a model was trained.
"""
import numpy as np

from .preprocessing import crop_pulses, make_pairs

def pair_type(name):
    """The Pairs subclass named `name`; ValueError if there is none."""
    if name not in PAIRS:
        raise ValueError(f"pairs must be one of {', '.join(repr(p) for p in PAIRS)} (got {name!r}).")
    return PAIRS[name]


class Pairs:
    """
    Base of the pair generators. A subclass sets

      name     its name (the config's `pairs`)
      redraw   True to draw new training pairs every epoch (validation pairs are drawn once)

    and, if it needs to, draw() (default: make_pairs of each pulse with itself); fit() if it measures what it needs
    on the training pulses; figure() if it has something to show. The instance holds
    the config (`cfg`, with time_step and threshold), the crop (`before`, `after`, samples around the edge sample),
    `max_delay` (ns), `label` (the model's name, for messages), `device` (the torch device training runs on) and
    `window` (what preprocessing.window_from_singles measured on the training pulses, None if the config sets the
    whole crop). For `mltiming train` to continue a run exactly
    (training.train_model), draws must come from numpy's or torch's global random state, or from generators that
    fit() makes again from the seed.
    """
    name = None
    redraw = False

    def __init__(self, cfg, before, after, max_delay, label = 'model', device = 'cpu', window = None):
        self.cfg, self.before, self.after, self.max_delay, self.label = cfg, before, after, max_delay, label
        self.device, self.window = device, window

    def fit(self, train_pulses):
        """Measure what the pairs need on the training pulses (N, M). Returns entries for the checkpoint metadata."""
        return {}

    def figure(self, pulses, pairs, labels, prefix):
        """Save a figure of the pairs (prefix + '_<name>.png'), from the training pulses and their first draw; it must
        draw no random numbers. Default: none."""

    def draw(self, pulses, split = 'train'):
        """Pairs (N, before + after, 2) float32 and labels (N,) float32, ns (member 0's time minus member 1's) from
        pulses (N, M) of this detector; split is 'train' or 'val'."""
        return make_pairs(pulses, self.edges(pulses), self.before, self.after, self.cfg.time_step, self.max_delay)

    def edges(self, pulses):
        """The edge sample of each pulse (crop_pulses)."""
        return crop_pulses(pulses, self.cfg.threshold, self.before, self.after)[1]


class RegularPairs(Pairs):
    """Each pulse paired with itself: two copies, each delayed by its own random whole number of samples."""
    name = 'regular'


class Redrawn(Pairs):
    """Base of the generators that draw new training pairs every epoch from a draws object (a1.A1Draws,
    splice.SpliceDraws) made once per split: training draws from torch's global random state (seeded by
    train_model), the validation pairs are one draw of their own (seed + 1). The noise segments come from each split's
    own pulses. A subclass sets fit (which sets self.measured), figure and draws(pulses, bank)."""
    redraw = True

    def start(self):
        self.rng = np.random.default_rng(self.cfg.seed)
        self.draws = {}

    def draw(self, pulses, split = 'train'):
        import torch
        from .a1 import noise_bank
        if split not in self.draws:
            cfg, x = self.cfg, np.asarray(pulses)
            bank = noise_bank(x, self.before + self.after, cfg.time_step, cfg.threshold, self.rng,
                              baseline_samples = cfg.baseline_samples)
            draws = self.make_draws(x, bank)
            if draws.dropped:
                print(f'{self.label}: {draws.dropped} {split} pulses without a foot at every {self.levels} level left '
                      'out', flush = True)
            self.draws[split] = draws
        g = torch.Generator(device = self.device).manual_seed(self.cfg.seed + 1) if split == 'val' else None
        pairs, labels = self.draws[split](g)
        return pairs.cpu().numpy(), labels.cpu().numpy()


class A1Pairs(Redrawn):
    """A1 pairs (mltiming.a1): fit measures the A1 settings on the training pulses."""
    name = 'A1'
    levels = 'pivot'

    def fit(self, train_pulses):
        from .a1 import K_SIGMA, a1_settings
        from .preprocessing import crop_end_level
        cfg, w = self.cfg, self.window
        end = (w['end_level'] if w is not None and w['after'] == self.after else
               crop_end_level(train_pulses, self.after, cfg.threshold))
        s = self.measured = a1_settings(train_pulses, end, cfg.time_step, cfg.threshold,
                                        baseline_samples = cfg.baseline_samples)
        self.start()
        q = np.percentile(s['ratios'], [0.5, 99.5])
        print(f"{self.label}: A1 pivot {100 * s['pivot_lo']:.2f} % ({K_SIGMA:g} x baseline sd) - "
              f"{100 * s['pivot_hi']:.2f} %; stretch: the rise-time ratio of a random training pulse (rise from "
              f"{100 * s['pivot_lo']:.2f} % to {100 * s['end_level']:.1f} %, where the undelayed crop ends: median "
              f"{s['rise_time_ns']:.2f} ns, spread {100 * s['ratio_spread']:.2f} %, 99 % of the ratios in {q[0]:.3f} - "
              f"{q[1]:.3f}); noise: segments of the detector's own baselines", flush = True)
        return {'a1': {k: v for k, v in s.items() if k != 'ratios'} | {'ratio_range_99': q.tolist()}}

    def figure(self, pulses, pairs, labels, prefix):
        from .a1 import plot_a1
        plot_a1(np.asarray(pulses), self.measured, pairs, labels, self.before, self.cfg.time_step, self.cfg.threshold,
                self.label, f'{prefix}_a1.png')

    def make_draws(self, x, bank):
        from .a1 import A1Draws
        cfg = self.cfg
        return A1Draws(x, self.before, self.after, cfg.time_step, self.max_delay, self.measured, bank, cfg.threshold,
                       self.device)


class SplicePairs(Redrawn):
    """Splice pairs (mltiming.splice): fit measures the junction range on the training pulses; donors come from the
    pulses of the same split."""
    name = 'splice'
    levels = 'junction'

    def fit(self, train_pulses):
        from .splice import DONOR_SHARE, K_SIGMA, splice_settings
        cfg = self.cfg
        s = self.measured = splice_settings(np.asarray(train_pulses), cfg.time_step, cfg.threshold,
                                            baseline_samples = cfg.baseline_samples)
        self.start()
        print(f"{self.label}: splice junction {100 * s['junction_lo']:.2f} % ({K_SIGMA:g} x baseline sd) - "
              f"{100 * s['junction_hi']:.2f} %; donors within {100 * DONOR_SHARE:.2g} % of the pulses in slope at the "
              "junction; noise: segments of the detector's own baselines", flush = True)
        return {'splice': s | {'donor_share': DONOR_SHARE}}

    def figure(self, pulses, pairs, labels, prefix):
        from .splice import plot_splice
        plot_splice(np.asarray(pulses), self.measured, pairs, labels, self.before, self.cfg.time_step,
                    self.cfg.threshold, self.label, f'{prefix}_splice.png')

    def make_draws(self, x, bank):
        from .splice import SpliceDraws
        cfg = self.cfg
        return SpliceDraws(x, self.before, self.after, cfg.time_step, self.max_delay, self.measured, bank,
                           cfg.threshold, self.device)


PAIRS = {p.name: p for p in (RegularPairs, A1Pairs, SplicePairs)}
