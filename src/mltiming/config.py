"""Settings: one experiment file (YAML; `mltiming config` prints it with every default) holds the data and their
splits (DATASET_KEYS, read by mltiming.prepare) and the training settings, all flat.

The training settings are the common ones (the Config fields) and the own settings of the model type and pair
generator (their `settings`, e.g. num_neurons). `plugins` lists Python files
(relative to the YAML file) or modules to import first: model types and pair generators they register are then
accepted as `model_type` and `pairs`, with their settings.
"""
import importlib
import importlib.util
import math
import os
import warnings
from dataclasses import dataclass, field, fields, replace

import yaml


@dataclass
class Config:
    time_step: float = None           # sampling step of the data (ns); required
    pairs: str = 'regular'            # how training pairs are made (mltiming.pairs): regular, A1, or a registered one
    # Crop and pair delays: None (default) measures them on each detector's training pulses
    # (preprocessing.window_from_singles); values (ns) override
    threshold: float = 0.1            # crop reference: crossing of this fraction of the maximum
    before_ns: float = None           # kept before the crossing
    after_ns: float = None            # kept after it
    max_delay_ns: float = None        # max random delay of each pair member
    baseline_samples: int = None      # baseline samples at the start of each record (None: the first 40 ns, ending
                                      # 8 ns before the edge); for records with a short pre-trigger
    model_type: str = 'CNN'           # mltiming.models: CNN, MLPWAVE, MLP, KAN, or a registered one
    seed: int = 42
    batch_size: int = 32
    epochs: int = 750
    patience: int = None              # stop once the validation loss has not reached a new minimum for this many
                                      # epochs, keeping the weights of its lowest (None: every epoch, the last kept)
    learning_rate: float = 1e-5
    ctr_every: int = None             # mltiming train: the CTR on the held-out test coincidences every this many
                                      # epochs (the knee); needs two detectors or more
    settings: dict = field(default_factory = dict)   # given own settings of model types and pair generators
    plugins: list = field(default_factory = list)    # imported before the config is checked (absolute paths, modules)

    @property
    def before(self):
        """Crop samples before the edge sample, if before_ns is set (None: measured at training)."""
        return None if self.before_ns is None else math.ceil(self.before_ns / require_time_step(self) - 1e-9)

    @property
    def after(self):
        """Crop samples from the edge sample on, if after_ns is set (None: measured at training)."""
        return None if self.after_ns is None else math.ceil(self.after_ns / require_time_step(self) - 1e-9)

    def setting(self, name):
        """An own setting of the model type or the pair generator: as given, else their default."""
        if name in self.settings:
            return self.settings[name]
        for spec in components(self):
            if name in spec.settings:
                return spec.settings[name]
        raise KeyError(f'{name} is not a setting of model type {self.model_type} or {self.pairs} pairs')

    def own_settings(self, spec):
        """{name: value} of every setting `spec` (a model type or pair generator) declares."""
        return {k: self.settings.get(k, v) for k, v in spec.settings.items()}


FIELDS = {f.name: f.type for f in fields(Config) if f.name not in ('settings', 'plugins')}
POSITIVE = ('time_step', 'epochs', 'patience', 'batch_size', 'learning_rate', 'ctr_every', 'before_ns', 'after_ns', 'max_delay_ns', 'baseline_samples', 'gate_fwhm',
            'n_events', 'n_train', 'n_val')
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


def components(cfg):
    """The config's model type and pair generator classes."""
    from .models import model_type
    from .pairs import pair_type
    return model_type(cfg.model_type), pair_type(cfg.pairs)


def declared_settings():
    """{name: default} of the settings any registered model type or pair generator declares."""
    from .models import MODELS
    from .pairs import PAIRS
    out = {}
    for spec in list(MODELS.values()) + list(PAIRS.values()):
        for k, v in spec.settings.items():
            out.setdefault(k, v)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Types: YAML reads 1e-4 as a string, and a mistyped value should stop the run before any work is done
# ----------------------------------------------------------------------------------------------------------------------
def typed(name, value, kind, where = ''):
    """value as `kind` (float, int, str, list, dict, or a tuple of them); None stays None. Numbers may come as numeric
    strings (YAML's 1e-4). ValueError naming `where` and `name` otherwise."""
    if value is None:
        return None
    kinds = kind if isinstance(kind, tuple) else (kind,)
    for k in kinds:
        if k is float and not isinstance(value, bool):
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, str):
                try:
                    return float(value)
                except ValueError:
                    pass
        elif k is int and not isinstance(value, bool):
            if isinstance(value, int):
                return value
            if isinstance(value, float) and value.is_integer():
                return int(value)
            if isinstance(value, str) and value.strip().lstrip('-').isdigit():
                return int(value)
        elif k is list and isinstance(value, (list, tuple)):
            return list(value)
        elif k not in (float, int, list) and isinstance(value, k):
            return value
    names = {float: 'a number', int: 'a whole number', str: 'a string', list: 'a list', dict: 'a mapping {key: value}'}
    raise ValueError(f"{where}{name} must be {' or '.join(names.get(k, k.__name__) for k in kinds)} (got {value!r})")


# ----------------------------------------------------------------------------------------------------------------------
# Plugins
# ----------------------------------------------------------------------------------------------------------------------
_LOADED = {}


def load_plugins(plugins, base = '.'):
    """Import each plugin (a .py file, relative to `base`, or a module name) once. Returns their absolute paths or
    module names, as Config.plugins keeps them."""
    out = []
    for p in typed('plugins', plugins, list) or []:
        p = typed('plugins entry', p, str)
        if p.endswith('.py'):
            path = os.path.abspath(os.path.join(base, os.path.expanduser(p)))
            if path not in _LOADED:
                if not os.path.isfile(path):
                    raise FileNotFoundError(f'plugin {p}: no file {path}')
                spec = importlib.util.spec_from_file_location(f'mltiming_plugin_{len(_LOADED)}', path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _LOADED[path] = module
            out.append(path)
        else:
            importlib.import_module(p)
            out.append(p)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Training config
# ----------------------------------------------------------------------------------------------------------------------
def load_config(path = None, **overrides):
    """Config from the defaults, then the training settings of the experiment file at `path` (if given; its dataset
    keys are load_experiment's), then the keyword overrides (None values are ignored). Plugins are imported first; then every key is checked: unknown keys, wrong types or ranges, unknown model
    types or pair generators, and what their own check finds, raise ValueError. A setting of another model type or
    pair generator given a non-default value is ignored with a warning."""
    values = {}
    where = f'{path}: ' if path else ''
    if path is not None:
        with open(path) as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f'{where}expected a mapping of settings')
        values.update({k: v for k, v in loaded.items() if k not in DATASET_KEYS})     # the data's: load_experiment
    values.update({k: v for k, v in overrides.items() if v is not None})
    base = os.path.dirname(os.path.abspath(path)) if path else '.'
    plugins = load_plugins(values.pop('plugins', None) or [], base)
    declared = declared_settings()
    settings = dict(values.pop('settings', None) or {})
    for k in list(values):
        if k not in FIELDS and k in declared:
            settings[k] = values.pop(k)
    unknown = sorted(set(values) - set(FIELDS))
    if unknown:
        raise ValueError(f"{where}unknown config key(s): {', '.join(unknown)}. Known: "
                         f"{', '.join(sorted(set(FIELDS) | set(declared) | set(DATASET_KEYS) | {'plugins'}))}.")
    for k, v in values.items():
        values[k] = check_range(k, typed(k, v, FIELDS[k], where), where)
    for k, v in settings.items():
        default = declared.get(k)
        if default is not None and not isinstance(default, (list, tuple)):
            settings[k] = typed(k, v, float if isinstance(default, float) else type(default), where)
    cfg = Config(**values, settings = settings, plugins = plugins)
    for spec in components(cfg):
        spec.check(cfg)
    warn_unused_settings(settings, components(cfg), where)
    return cfg


def warn_unused_settings(settings, specs, where = ''):
    """Warn about the settings none of `specs` (model types, pair generators) reads that differ from their default:
    probably meant for another model type or pairs."""
    used = {k for spec in specs for k in spec.settings}
    declared = declared_settings()
    names = ', '.join(spec.name for spec in specs)
    for k, v in settings.items():
        if k not in used and v != declared.get(k):
            warnings.warn(f'{where}{k} = {v!r} is ignored: no setting of {names}')


def require_time_step(cfg):
    """cfg.time_step; ValueError if it is not set."""
    if cfg.time_step is None:
        raise ValueError('time_step is not set: give the sampling step of your data (ns) in the config (time_step).')
    return cfg.time_step


def for_detectors(cfg, n):
    """n configs, one per detector: each per-detector setting of the model type and the pair generator given as a
    list is split, one value each (ValueError if the list is not n long)."""
    out = [dict(cfg.settings) for _ in range(n)]
    for spec in components(cfg):
        for k in spec.per_detector:
            v = cfg.settings.get(k)
            if isinstance(v, (list, tuple)):
                if len(v) != n:
                    raise ValueError(f'{k} has {len(v)} values for {n} detector(s): give one, or one per detector')
                for s, x in zip(out, v):
                    s[k] = x
    return [replace(cfg, settings = s) for s in out]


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
        raise ValueError(f'{where}`pairs` is required: regular (each pulse paired with itself) or A1 (each copy also '
                         'with its own rise-time stretch and baseline noise), or a pair generator '
                         'a plugin registers')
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
    exp['detectors'] = detector_channels(None, exp['detectors'], where)
    here = os.path.dirname(os.path.abspath(path))
    for k in ('data', 'out'):
        exp[k] = os.path.join(here, os.path.expanduser(exp[k]))
    exp['yaml'] = os.path.abspath(path)
    return exp, cfg
