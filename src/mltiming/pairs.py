"""Training pairs: how two pulses with a known time difference are made from one detector's singles.

A pair generator is a subclass of Pairs registered under a name, the config's `pairs`. train_model builds one per
model with the crop and the delays, lets it measure what it needs on the training pulses (`fit`), and draws the
training and validation pairs (`draw`): once, or again every epoch if the generator sets `redraw`.

The package's generator, `virtual`, pairs each pulse with itself: two copies, each delayed by its own random whole
number of samples (preprocessing.make_pairs). Others are added with `register_pairs` (a subclass with its own
`name`), from Python or a config's `plugins`, and are then accepted wherever `pairs` is, with their own settings.
Their checkpoints are ordinary checkpoints: inference does not depend on how the model was trained.
"""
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
    `max_delay` (ns) and `label` (the model's name, for messages). For `mltiming train` to continue a run exactly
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

    def __init__(self, cfg, before, after, max_delay, label = 'model'):
        self.cfg, self.before, self.after, self.max_delay, self.label = cfg, before, after, max_delay, label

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
class VirtualPairs(Pairs):
    """Each pulse paired with itself: two copies, each delayed by its own random whole number of samples."""
    name = 'virtual'
