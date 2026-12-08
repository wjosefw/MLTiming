"""Training pairs: how two pulses with a known time difference are made from one detector's singles.

A pair generator is a subclass of Pairs registered under a name, the config's `pairs`. train_model builds one per
model with the crop and the delays, lets it measure what it needs on the training pulses (`fit`), and draws the
training and validation pairs (`draw`): once, or again every epoch if the generator sets `redraw`. Two come with the
package:

  virtual  two copies of each pulse, each delayed by its own random whole number of samples; one record per
           detector, (N, M)
  real     the pulse and its second recording (e.g. the signal split through a cable), each delayed further; two
           records per detector, (N, M, 2): the timed channel, then its copy

Others are added with `register_pairs` (a subclass with its own `name`), from Python or a config's `plugins`, and
are then accepted wherever `pairs` is, with their own settings. Their checkpoints are ordinary checkpoints: inference
does not depend on how the model was trained.
"""
import warnings

import numpy as np

from .preprocessing import COPY_DELAY_LEVELS, copy_delay, crop_pulses, real_pairs, virtual_pairs

# Real pairs: checks of the given copy delay against the data
COPY_DELAY_TOLERANCE_NS = 0.05   # warn if the given delay and the one measured (median over COPY_DELAY_LEVELS) differ more
COPY_SHAPE_TOLERANCE_NS = 0.02   # warn if the measured delay changes more than this across COPY_DELAY_LEVELS
PHASE_LOCK_SAMPLES = 0.1         # warn if the measured delay is this close to a whole number of samples (same phase)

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
      records  pulse records per detector: 1, pulses (N, M); 2, the timed channel and its copy (N, M, 2). The crop,
               the window and the timing always concern the timed record.
      redraw   True to draw new training pairs every epoch (validation pairs are drawn once)
      settings its own config keys and their defaults, stored in the checkpoint metadata (read with self.setting)
      per_detector  settings that may be given as one value per detector (a list, split by the command line)

    and implements draw(); fit() if it measures what it needs on the training pulses; check(cfg) (a classmethod)
    to reject settings before any work is done. The instance holds the config (`cfg`, with time_step and threshold),
    the crop (`before`, `after`, samples around the edge sample), `max_delay` (ns) and `label` (the model's name, for
    messages).
    """
    name = None
    records = 1
    redraw = False
    settings = {}
    per_detector = ()

    @classmethod
    def check(cls, cfg):
        pass

    def setting(self, name):
        return self.cfg.setting(name)

    def __init__(self, cfg, before, after, max_delay, label = 'model'):
        self.cfg, self.before, self.after, self.max_delay, self.label = cfg, before, after, max_delay, label

    def fit(self, train_pulses):
        """Measure what the pairs need on the training pulses. Returns entries for the checkpoint metadata."""
        return {}

    def draw(self, pulses, split = 'train'):
        """Pairs (N, before + after, 2) float32 and labels (N,) float32, ns (member 0's time minus member 1's) from
        pulses of this detector; split is 'train' or 'val'."""
        raise NotImplementedError

    def edges(self, pulses):
        """The edge sample of each pulse's timed record (crop_pulses)."""
        timed = pulses[:, :, 0] if self.records == 2 else pulses
        return crop_pulses(timed, self.cfg.threshold, self.before, self.after)[1]


@register_pairs
class VirtualPairs(Pairs):
    """Two copies of each pulse, each delayed by its own random whole number of samples (preprocessing.virtual_pairs)."""
    name = 'virtual'

    def draw(self, pulses, split = 'train'):
        return virtual_pairs(pulses, self.edges(pulses), self.before, self.after, self.cfg.time_step, self.max_delay)


@register_pairs
class RealPairs(Pairs):
    """The pulse and its copy, each delayed further (preprocessing.real_pairs). copy_delay_ns (required): the delay
    of the copy after the timed channel (ns, either sign), e.g. from the cable length; one value, or one per detector.
    fit measures it at COPY_DELAY_LEVELS and warns if the data disagree with it."""
    name = 'real'
    records = 2
    settings = {'copy_delay_ns': None}
    per_detector = ('copy_delay_ns',)

    @classmethod
    def check(cls, cfg):
        v = cfg.setting('copy_delay_ns')
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            _copy_delay(x)

    def fit(self, train_pulses):
        cfg, name = self.cfg, self.label
        self.delay_ns = delay_ns = _copy_delay(self.setting('copy_delay_ns'))
        timed, copies = train_pulses[:20000, :, 0], train_pulses[:20000, :, 1]
        measured = {f: copy_delay(timed, copies, cfg.time_step, f) for f in COPY_DELAY_LEVELS}
        values = np.array(list(measured.values()))
        phase = delay_ns / cfg.time_step
        print(f'{name}: real pairs, copy delay {delay_ns:+.4f} ns ({phase:+.3f} samples); measured '
              + ', '.join(f'{v:+.4f} ns at {100 * f:g} %' for f, v in measured.items()), flush = True)
        if abs(delay_ns - np.median(values)) > COPY_DELAY_TOLERANCE_NS:
            warnings.warn(f'{name}: the copy delay given ({delay_ns:+.4f} ns) and the one in the data '
                          f'({np.median(values):+.4f} ns, median of the {", ".join(f"{100 * f:g}" for f in measured)} % '
                          'crossings, copy minus timed) differ by more than '
                          f'{1000 * COPY_DELAY_TOLERANCE_NS:g} ps: every label is off by the difference. Check the '
                          'channels, the sign, and offsets of the channels or connectors besides the cable.')
        if np.ptp(values) > COPY_SHAPE_TOLERANCE_NS:
            warnings.warn(f'{name}: the measured copy delay changes by {1000 * np.ptp(values):.0f} ps across the '
                          f'{", ".join(f"{100 * f:g}" for f in measured)} % levels: the copy\'s edge has another '
                          'shape, not only a delay.')
        locked = np.median(values) / cfg.time_step                  # the sampling phase is the data's, not the label's
        if abs(locked - round(locked)) < PHASE_LOCK_SAMPLES:
            warnings.warn(f'{name}: the copy delay in the data is a whole number of samples ({locked:+.3f}): both '
                          'records are sampled at the same phase, so the pairs cannot show phase-dependent timing '
                          'errors. A delay away from whole (and half) samples is better.')
        return {'copy_delay_ns': delay_ns, 'copy_delay_measured_ns': {f'{f:g}': v for f, v in measured.items()}}

    def draw(self, pulses, split = 'train'):
        return real_pairs(pulses[:, :, 0], pulses[:, :, 1], self.edges(pulses), self.before, self.after,
                          self.cfg.time_step, self.max_delay, self.delay_ns)


def _copy_delay(value):
    """The one copy delay (ns) of a real-pair training run, from config.copy_delay_ns."""
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f'copy_delay_ns holds {len(value)} values (one per detector); train_model trains one '
                             'detector: give it that detector\'s value.')
        value = value[0]
    if value is None:
        raise ValueError('Real pairs need copy_delay_ns: the delay of the copy after the timed channel (ns, either '
                         'sign), e.g. from the cable length; one value, or one per detector.')
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f'copy_delay_ns must be a number of ns (got {value!r})') from None
