"""Training pairs: how two pulses with a known time difference are made from one detector's singles.

A pair generator is a subclass of Pairs registered under a name, the config's `pairs`. train_model builds one per
model with the crop and the delays, lets it measure what it needs on the training pulses (`fit`), and draws the
training and validation pairs (`draw`): once, or again every epoch if the generator sets `redraw`.

The package's generators (both virtual pairs: made from one detector's singles alone):

  regular  each pulse paired with itself: two copies, each delayed by its own random whole number of samples
           (preprocessing.make_pairs)
  A1       regular pairs whose members also get their own rise-time stretch and their own baseline noise, redrawn
           every epoch, every setting measured on the training singles (mltiming.a1)

Others are added with `register_pairs` (a subclass with its own `name`), from Python or a config's `plugins`, and
are then accepted wherever `pairs` is, with their own settings. Their checkpoints are ordinary checkpoints: inference
does not depend on how the model was trained.
"""
import numpy as np

from .preprocessing import crop_pulses, make_pairs

PAIRS = {}


def register_pairs(cls):
    """Register a Pairs subclass under its `name` (usable as a class decorator). Returns the class."""
    if not (isinstance(cls, type) and issubclass(cls, Pairs) and cls.name):
        raise ValueError('register_pairs takes a subclass of Pairs with a name.')
    PAIRS[cls.name] = cls
    return cls


def pair_type(name):
    """The Pairs subclass registered as `name`; ValueError if there is none."""
    if name not in PAIRS:
        raise ValueError(f"pairs must be one of {', '.join(repr(p) for p in PAIRS)} (got {name!r}).")
    return PAIRS[name]


class Pairs:
    """
    Base of the pair generators. A subclass sets

      name     its name (the config's `pairs`)
      redraw   True to draw new training pairs every epoch (validation pairs are drawn once)
      settings its own config keys and their defaults, stored in the checkpoint metadata (read with self.setting)
      per_detector  settings that may be given as one value per detector (a list, split by config.for_detectors)

    and, if it needs to, draw() (default: make_pairs of each pulse with itself); fit() if it measures what it needs
    on the training pulses; check(cfg) (a classmethod) to reject settings before any work is done. The instance holds
    the config (`cfg`, with time_step and threshold), the crop (`before`, `after`, samples around the edge sample),
    `max_delay` (ns), `label` (the model's name, for messages) and `device` (the torch device training runs on). For `mltiming train` to continue a run exactly
    (training.train_model), draws must come from numpy's or torch's global random state, or from generators that
    fit() makes again from the seed.
    """
    name = None
    redraw = False
    settings = {}
    per_detector = ()

    @classmethod
    def check(cls, cfg):
        pass

    def setting(self, name):
        return self.cfg.setting(name)

    def __init__(self, cfg, before, after, max_delay, label = 'model', device = 'cpu'):
        self.cfg, self.before, self.after, self.max_delay, self.label = cfg, before, after, max_delay, label
        self.device = device

    def fit(self, train_pulses):
        """Measure what the pairs need on the training pulses (N, M). Returns entries for the checkpoint metadata."""
        return {}

    def draw(self, pulses, split = 'train'):
        """Pairs (N, before + after, 2) float32 and labels (N,) float32, ns (member 0's time minus member 1's) from
        pulses (N, M) of this detector; split is 'train' or 'val'."""
        return make_pairs(pulses, self.edges(pulses), self.before, self.after, self.cfg.time_step, self.max_delay)

    def edges(self, pulses):
        """The edge sample of each pulse (crop_pulses)."""
        return crop_pulses(pulses, self.cfg.threshold, self.before, self.after)[1]


@register_pairs
class RegularPairs(Pairs):
    """Each pulse paired with itself: two copies, each delayed by its own random whole number of samples."""
    name = 'regular'


@register_pairs
class A1Pairs(Pairs):
    """A1 pairs (mltiming.a1): fit measures the A1 settings on the training pulses; every training draw is a fresh A1
    draw (torch's global random state, seeded by train_model), the validation pairs one draw of their own (seed + 1).
    The noise segments come from each split's own pulses."""
    name = 'A1'
    redraw = True

    def fit(self, train_pulses):
        from .a1 import K_SIGMA, STRETCH_CLAMP, a1_settings
        cfg = self.cfg
        s = self.measured = a1_settings(np.asarray(train_pulses), self.after, self.max_delay, cfg.time_step,
                                        cfg.threshold, baseline_samples = cfg.baseline_samples)
        self.rng = np.random.default_rng(cfg.seed)
        self.draws = {}
        print(f"{self.label}: A1 pivot {100 * s['pivot_lo']:.2f} % ({K_SIGMA:g} x baseline sd) - "
              f"{100 * s['pivot_hi']:.0f} %, stretch {100 * s['stretch']:.2f} % (rise {100 * s['pivot_lo']:.2f} -> "
              f"{100 * s['window_level']:.1f} %), baseline noise as recorded", flush = True)
        return {'a1': {k: v for k, v in s.items() if k != 'stretch_info'} | {
            'stretch_clamp': STRETCH_CLAMP, 'rise_time_ns': s['stretch_info']['median_ns']}}

    def draw(self, pulses, split = 'train'):
        import torch
        from .a1 import A1Draws, noise_bank
        if split not in self.draws:
            cfg, x = self.cfg, np.asarray(pulses)
            bank = noise_bank(x, self.before + self.after, cfg.time_step, cfg.threshold, self.rng,
                              baseline_samples = cfg.baseline_samples)
            draws = A1Draws(x, self.before, self.after, cfg.time_step, self.max_delay, self.measured, bank,
                            cfg.threshold, self.device)
            if draws.dropped:
                print(f'{self.label}: {draws.dropped} {split} pulses without a foot at every pivot level left out',
                      flush = True)
            self.draws[split] = draws
        g = torch.Generator(device = self.device).manual_seed(self.cfg.seed + 1) if split == 'val' else None
        pairs, labels = self.draws[split](g)
        return pairs.cpu().numpy(), labels.cpu().numpy()
