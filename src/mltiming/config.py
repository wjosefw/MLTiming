"""Training settings: defaults here, overridden by a YAML file (configs/default.yaml) and command-line flags."""
import math
from dataclasses import dataclass, field, fields

import yaml


@dataclass
class Config:
    # Data
    time_step: float = None           # sampling step of your data (ns); required: no default fits every digitiser

    # Training pairs: 'virtual' (two delayed copies of each pulse; one pulse set per detector) or 'real' (the
    # detector's signal recorded twice, e.g. split with a cable delay between the copies; two pulse sets per
    # detector, (N, M, 2): the timed channel, then its copy)
    pairs: str = 'virtual'
    copy_delay_ns: object = None      # real pairs (required): delay of the copy after the timed channel (ns, either
                                      # sign), e.g. from the cable length; one value for every detector, or a list
                                      # with one per detector. Training also measures it and warns if they disagree.

    # Crop and pair delays. None (default): measured on each detector's training pulses (of the timed channel)
    # (preprocessing.window_from_singles: the crop keeps ~4 baseline samples before the pulse leaves the noise
    # and ends at ~30 % of the edge; the delay keeps every copy's edge up to 5 %). Set them to override.
    threshold: float = 0.1            # crop reference: crossing of this fraction of the maximum
    before_ns: float = None           # kept before the crossing
    after_ns: float = None            # kept after it
    max_delay_ns: float = None        # max random delay of each pair member

    # Model
    model_type: str = 'CNN'           # CNN, MLPWAVE (MLP on the crop), MLP (on moments) or KAN (on moments)
    num_neurons: int = 16             # MLP / MLPWAVE hidden layer width
    moments_order: int = 3            # MLP / KAN inputs
    kan_architecture: list = field(default_factory = lambda: [3, 5, 1, 1])
    normalization_method: str = 'min-max'   # of the moments: 'min-max' or 'standardization'

    # Training
    seed: int = 42
    batch_size: int = 32
    epochs: int = 750
    learning_rate: float = 1e-5

    @property
    def before(self):
        """Crop samples before the edge sample, if before_ns is set (None: measured at training)."""
        return None if self.before_ns is None else math.ceil(self.before_ns / require_time_step(self) - 1e-9)

    @property
    def after(self):
        """Crop samples from the edge sample on, if after_ns is set (None: measured at training)."""
        return None if self.after_ns is None else math.ceil(self.after_ns / require_time_step(self) - 1e-9)


def load_config(path = None, **overrides):
    """Config from defaults, then the YAML file at `path` (if given), then the keyword overrides
    (None values are ignored). Unknown keys raise ValueError."""
    values = {}
    if path is not None:
        with open(path) as f:
            values.update(yaml.safe_load(f) or {})
    values.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in fields(Config)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"Unknown config key(s): {', '.join(unknown)}. Known: {', '.join(sorted(known))}.")
    check_pairs(values.get('pairs', Config.pairs))
    return Config(**values)


def require_time_step(cfg):
    """cfg.time_step; ValueError if it is not set."""
    if cfg.time_step is None:
        raise ValueError('time_step is not set: give the sampling step of your data (ns) in the config '
                         '(time_step) or with --time-step.')
    return cfg.time_step


def check_pairs(pairs):
    """pairs, if a pair generator is registered under it (pairs.py: 'virtual', 'real', or one added with
    register_pairs); ValueError otherwise."""
    from .pairs import pair_type
    pair_type(pairs)
    return pairs


# The dataset file of `mltiming prepare / reference / run`: what the data are (prepare.py), and what to train on them
DATASET_KEYS = ('data', 'out', 'time_step', 'detectors', 'polarity', 'baseline', 'integration_window', 'gate',
                'gate_fwhm', 'photopeak_search', 'n_events', 'n_train', 'n_val', 'n_test', 'threshold')
RUN_KEYS = ('models', 'pairs', 'train')


def read_dataset_file(path):
    """The dataset YAML file as a dict, its paths (data, out) relative to the file made absolute, and `yaml`
    its own path. ValueError on keys that are neither DATASET_KEYS nor RUN_KEYS."""
    import os
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    unknown = sorted(set(cfg) - set(DATASET_KEYS) - set(RUN_KEYS))
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {', '.join(unknown)}. Known: {', '.join(DATASET_KEYS + RUN_KEYS)}.")
    here = os.path.dirname(os.path.abspath(path))
    for k in ('data', 'out'):
        if cfg.get(k):
            cfg[k] = os.path.join(here, os.path.expanduser(cfg[k]))
    cfg['yaml'] = os.path.abspath(path)
    return cfg

