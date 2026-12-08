"""Training pairs: how two pulses with a known time difference are made from one detector's singles.

A pair generator is a subclass of Pairs registered under a name, the config's `pairs`. train_model builds one per
model with the crop and the delays, lets it measure what it needs on the training pulses (`fit`), and draws the
training and validation pairs (`draw`): once, or again every epoch if the generator sets `redraw`.

Every pair is a pulse and its copy, each delayed by its own random whole number of samples (preprocessing.make_pairs);
the pulses come as [timed, copy] records, (N, M, 2) (Pairs.records). Two generators come with the package; they
differ only in the copy:

  virtual  the copy is the pulse itself (one record per detector is enough)
  real     the copy is a second recording of the pulse (e.g. the signal split through a cable), with its own noise

Others are added with `register_pairs` (a subclass with its own `name`), from Python or a config's `plugins`, and
are then accepted wherever `pairs` is, with their own settings. Their checkpoints are ordinary checkpoints: inference
does not depend on how the model was trained.
"""
import warnings

import numpy as np

from .preprocessing import COPY_DELAY_LEVELS, copy_delay, crop_pulses, make_pairs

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
      recorded_copy  True if the copy must be a second recording of the pulse (the pulses given as (N, M, 2)); False
               to pair each pulse with itself (any recorded copy is ignored). The crop, the window and the timing
               always concern the timed record.
      redraw   True to draw new training pairs every epoch (validation pairs are drawn once)
      settings its own config keys and their defaults, stored in the checkpoint metadata (read with self.setting)
      per_detector  settings that may be given as one value per detector (a list, split by config.for_detectors)

    and, if it needs to, draw() (default: make_pairs of the timed record and its copy, the copy `delay_ns` later);
    fit() if it measures what it needs on the training pulses; check(cfg) (a classmethod)
    to reject settings before any work is done. The instance holds the config (`cfg`, with time_step and threshold),
    the crop (`before`, `after`, samples around the edge sample), `max_delay` (ns) and `label` (the model's name, for
    messages).
    """
    name = None
    recorded_copy = False
    delay_ns = 0.0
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

    @classmethod
    def records(cls, pulses, name = 'pulses'):
        """The pulses as [timed, copy] records (N, M, 2): (N, M) pulses are their own copy; (N, M, 2) records keep
        their copy if the generator uses recorded copies, else their timed record is its own copy."""
        x = np.asarray(pulses)
        if x.ndim == 3 and x.shape[2] == 2:
            return x if cls.recorded_copy else np.stack([x[:, :, 0], x[:, :, 0]], axis = 2)
        if x.ndim == 2 and not cls.recorded_copy:
            return np.stack([x, x], axis = 2)
        if cls.recorded_copy:
            raise ValueError(f'{name}: {cls.name} pairs need each pulse and its recorded copy, (N, M, 2): the timed '
                             f'channel, then the copy (in an experiment file, detectors as [timed, copy] channels). '
                             f'Got shape {x.shape}.')
        raise ValueError(f'{name}: expected pulses (N, M), or [timed, copy] records (N, M, 2); got shape {x.shape}.')

    def fit(self, train_pulses):
        """Measure what the pairs need on the training pulses. Returns entries for the checkpoint metadata."""
        return {}

    def draw(self, pulses, split = 'train'):
        """Pairs (N, before + after, 2) float32 and labels (N,) float32, ns (member 0's time minus member 1's) from
        [timed, copy] records (N, M, 2) of this detector; split is 'train' or 'val'."""
        return make_pairs(pulses[:, :, 0], pulses[:, :, 1], self.edges(pulses), self.before, self.after,
                          self.cfg.time_step, self.max_delay, self.delay_ns)

    def edges(self, pulses):
        """The edge sample of each pulse's timed record (crop_pulses)."""
        return crop_pulses(pulses[:, :, 0], self.cfg.threshold, self.before, self.after)[1]


@register_pairs
class VirtualPairs(Pairs):
    """Each pulse paired with itself: two copies, each delayed by its own random whole number of samples."""
    name = 'virtual'


@register_pairs
class RealPairs(Pairs):
    """Each pulse paired with its recorded copy, each delayed further. copy_delay_ns (required): the delay
    of the copy after the timed channel (ns, either sign), e.g. from the cable length; one value, or one per detector.
    fit measures it at COPY_DELAY_LEVELS and warns if the data disagree with it."""
    name = 'real'
    recorded_copy = True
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
