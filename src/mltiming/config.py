"""Settings: one experiment file (YAML; `mltiming config` prints it with every default) holds the data and their
splits (DATASET_KEYS, read by mltiming.prepare) and the training settings (the Config fields), all flat.
"""
import math
import os
from dataclasses import dataclass, field, fields

import yaml


@dataclass
class Config:
    time_step: float = None           # sampling step of the data (ns); required
    pairs: str = 'regular'            # how training pairs are made (mltiming.pairs): regular, A1 or splice
    # Crop and pair delays: None (default) measures them on each detector's training pulses
    # (preprocessing.window_from_singles); values (ns) override
    threshold: float = 0.1            # crop reference: crossing of this fraction of the maximum
    before_ns: float = None           # kept before the crossing
    after_ns: float = None            # kept after it
    max_delay_ns: float = None        # max random delay of each pair member
    baseline_samples: int = None      # baseline samples at the start of each record (None: the first 40 ns, ending
                                      # 8 ns before the edge); for records with a short pre-trigger (how much
                                      # baseline a record has depends on the dataset: usually 40 ns, not always)
    model_type: str = 'CNN'           # mltiming.models: CNN, MLPWAVE, MLP or KAN
    num_neurons: int = 16             # MLP / MLPWAVE hidden layer width
    moments_order: int = 3            # MLP / KAN inputs
    normalization_method: str = 'min-max'   # of the moments: min-max or standardization
    kan_architecture: list = field(default_factory = lambda: [3, 5, 1, 1])
    seed: int = 42
    batch_size: int = 32
    epochs: int = 750
    patience: int = None              # stop once the validation loss has not reached a new minimum for this many
                                      # epochs, keeping the weights of its lowest (None: every epoch, the last kept)
    learning_rate: float = 1e-5
    ctr_every: int = None             # mltiming train: the CTR on the validation coincidences every this many
                                      # epochs (the knee); needs two detectors or more

    @property
    def before(self):
        """Crop samples before the edge sample, if before_ns is set (None: measured at training)."""
        return None if self.before_ns is None else math.ceil(self.before_ns / require_time_step(self) - 1e-9)

    @property
    def after(self):
        """Crop samples from the edge sample on, if after_ns is set (None: measured at training)."""
        return None if self.after_ns is None else math.ceil(self.after_ns / require_time_step(self) - 1e-9)



FIELDS = {f.name: f.type for f in fields(Config)}
POSITIVE = ('time_step', 'epochs', 'patience', 'batch_size', 'learning_rate', 'ctr_every', 'before_ns', 'after_ns',
            'max_delay_ns', 'baseline_samples', 'num_neurons', 'moments_order', 'gate_fwhm', 'n_events', 'n_train', 'n_val')
FRACTION = ('threshold',)                # strictly between 0 and 1 (of the pulse maximum)


def check_range(name, value, where = ''):
    """ValueError if a POSITIVE setting is not > 0, or a FRACTION not in (0, 1)."""
    if value is None:
        return value
    if name in POSITIVE and not value > 0:
        raise ValueError(f'{where}{name} must be greater than 0 (got {value!r})')
    if name in FRACTION and not 0 < value < 1:
        raise ValueError(f'{where}{name} must be between 0 and 1 (a fraction of the pulse maximum; got {value!r})')
    return value


def check_components(cfg):
    """ValueError unless the config names a model type and pair generator that exist, and, for a KAN, one whose
    inputs are the moments (ImportError without efficient-kan)."""
    from .models import kan, model_type
    from .pairs import pair_type
    model_type(cfg.model_type), pair_type(cfg.pairs)
    if cfg.model_type == 'KAN':
        if cfg.kan_architecture[0] != cfg.moments_order:
            raise ValueError(f'The KAN reads {cfg.moments_order} moments (moments_order), but kan_architecture starts '
                             f'with {cfg.kan_architecture[0]} inputs: make them equal.')
        kan()


# ----------------------------------------------------------------------------------------------------------------------
# Types: YAML reads 1e-4 as a string, and a mistyped value should stop the run before any work is done
# ----------------------------------------------------------------------------------------------------------------------
def typed(name, value, kind, where = ''):
    """value as `kind` (float, int, str, list or dict); None stays None. Numbers may come as numeric strings (YAML's
    1e-4). ValueError naming `where` and `name` otherwise."""
    if value is None:
        return None
    if kind is float and not isinstance(value, bool):
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                pass
    elif kind is int and not isinstance(value, bool):
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and value.strip().lstrip('-').isdigit():
            return int(value)
    elif kind is list and isinstance(value, (list, tuple)):
        return list(value)
    elif kind not in (float, int, list) and isinstance(value, kind):
        return value
    names = {float: 'a number', int: 'a whole number', str: 'a string', list: 'a list', dict: 'a mapping {key: value}'}
    raise ValueError(f"{where}{name} must be {names[kind]} (got {value!r})")


# ----------------------------------------------------------------------------------------------------------------------
# Training config
# ----------------------------------------------------------------------------------------------------------------------
def load_config(path = None, **overrides):
    """Config from the defaults, then the training settings of the experiment file at `path` (if given; its dataset
    keys are load_experiment's), then the keyword overrides (None values are ignored). Every key is checked: unknown
    keys, wrong types or ranges, and what check_components finds raise ValueError."""
    values = {}
    where = f'{path}: ' if path else ''
    if path is not None:
        with open(path) as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f'{where}expected a mapping of settings')
        values.update({k: v for k, v in loaded.items() if k not in DATASET_KEYS})     # the data's: load_experiment
    values.update({k: v for k, v in overrides.items() if v is not None})
    unknown = sorted(set(values) - set(FIELDS))
    if unknown:
        raise ValueError(f"{where}unknown config key(s): {', '.join(unknown)}. Known: "
                         f"{', '.join(sorted(set(FIELDS) | set(DATASET_KEYS)))}.")
    for k, v in values.items():
        values[k] = check_range(k, typed(k, v, FIELDS[k], where), where)
    cfg = Config(**values)
    check_components(cfg)
    return cfg


def require_time_step(cfg):
    """cfg.time_step; ValueError if it is not set."""
    if cfg.time_step is None:
        raise ValueError('time_step is not set: give the sampling step of your data (ns) in the config (time_step).')
    return cfg.time_step


# ----------------------------------------------------------------------------------------------------------------------
# The experiment file: the data and their splits (mltiming.prepare), then the training settings, all flat in one file
# ----------------------------------------------------------------------------------------------------------------------
DATASET_KEYS = {'data': str, 'out': str, 'detectors': dict, 'gate': dict, 'gate_fwhm': float, 'photopeak_search': dict,
                'n_events': int, 'n_train': int, 'n_val': int}


def load_experiment(path):
    """(exp, cfg) of the experiment file at `path`: exp its dataset keys (DATASET_KEYS, types checked; `data` and `out`
    relative to the file made absolute; `yaml` the file's own path), cfg its training Config (load_config). ValueError
    on a missing `data`, `out`, `time_step`, `pairs` or `detectors`, on a detector that is not one channel, and on
    whatever load_config finds."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    where = f'{path}: '
    if raw.get('pairs') is None:
        raise ValueError(f'{where}`pairs` is required: regular (each pulse paired with itself), A1 (each copy '
                         'also with its own rise-time stretch and baseline noise) or splice (each copy with the '
                         "pulse's foot, another pulse's upper edge and its own baseline noise)")
    if not raw.get('detectors'):
        raise ValueError(f'{where}`detectors` is required: the channel of each detector, {{A: 0, B: 1}}')
    cfg = load_config(path)
    exp = {k: check_range(k, typed(k, raw[k], kind, where), where) for k, kind in DATASET_KEYS.items() if k in raw}
    for k in ('data', 'out'):
        if not exp.get(k):
            raise ValueError(f'{where}`{k}` is required')
    if cfg.time_step is None:
        raise ValueError(f'{where}`time_step` is required: the sampling step of the data (ns)')
    from .data import detector_channels
    exp['detectors'] = detector_channels(exp['detectors'], where = where)
    here = os.path.dirname(os.path.abspath(path))
    for k in ('data', 'out'):
        exp[k] = os.path.join(here, os.path.expanduser(exp[k]))
    exp['yaml'] = os.path.abspath(path)
    return exp, cfg
