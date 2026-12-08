"""The networks, and the model types that use them.

A model type is a subclass of ModelType registered under a name, the config's `model_type`: it says what the network
reads (the cropped waveform, or the crop's moments), its own settings and how to build it from a checkpoint's metadata.
Four come with the package:

  CNN      a CNN on the cropped waveform
  MLPWAVE  an MLP on the cropped waveform
  MLP      an MLP on the crop's moments
  KAN      a KAN on the crop's moments (needs efficient-kan)

Others are added with `register_model` (a subclass with its own `name`), from Python or a config's `plugins`.
"""
import torch.nn as nn
import torch.nn.functional as F

MODELS = {}


def register_model(cls):
    """Register a ModelType subclass under its `name` (usable as a class decorator). Returns the class."""
    if not (isinstance(cls, type) and issubclass(cls, ModelType) and cls.name):
        raise ValueError('register_model takes a subclass of ModelType with a name.')
    if cls.features not in ('crop', 'moments'):
        raise ValueError(f"{cls.name}: features must be 'crop' or 'moments' (got {cls.features!r}).")
    MODELS[cls.name] = cls
    return cls


def model_type(name):
    """The ModelType subclass registered as `name`; ValueError if there is none."""
    if name not in MODELS:
        raise ValueError(f"model_type must be one of {', '.join(repr(m) for m in MODELS)} (got {name!r}); others are "
                         'added with mltiming.models.register_model, e.g. from a config\'s `plugins`.')
    return MODELS[name]


class ModelType:
    """
    Base of the model types. A subclass sets

      name        its name (the config's model_type)
      features    what the network reads: 'crop', the cropped waveform (before + after samples), or 'moments', the
                  crop's first `moments_order` moments, normalised by `normalization_method` (settings it must declare)
      min_points  the shortest crop it takes: train_model adds baseline samples before the crossing to reach it
      settings    its own config keys and their defaults, stored in the checkpoint metadata
      per_detector  settings that may be given as one value per detector (a list, split by config.for_detectors)

    and implements build(metadata): the torch module, (N, F) features to (N, 1) times. check(cfg) may raise
    ValueError (or ImportError) on settings it cannot use; load_config calls it.
    """
    name = None
    features = 'crop'
    min_points = 1
    settings = {}
    per_detector = ()

    @classmethod
    def check(cls, cfg):
        pass

    @classmethod
    def build(cls, metadata):
        raise NotImplementedError


MOMENT_SETTINGS = {'moments_order': 3, 'normalization_method': 'min-max'}   # 'min-max' or 'standardization'


def window(metadata):
    return int(metadata['before_samples'] + metadata['after_samples'])


class CNN(nn.Module):
    """Three convolution + max-pool blocks and two dense layers; input (N, M) or (N, 1, M) crops."""

    def __init__(self, n_points, num_outputs = 1):
        super().__init__()
        self.conv1 = self.conv_block(1, 16, 5)
        self.conv2 = self.conv_block(16, 32, 5)
        self.conv3 = self.conv_block(32, 64, 3)
        self.flatten_size = 64 * (n_points // 8)
        self.fc1 = nn.Linear(self.flatten_size, 16)
        self.fc2 = nn.Linear(16, num_outputs)
        self.dropout = nn.Dropout(p = 0.05)

    @staticmethod
    def conv_block(in_channels, out_channels, kernel_size):
        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size = kernel_size, padding = 'same', stride = 1),
            nn.MaxPool1d(kernel_size = 2),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x[:, None, :]
        x = self.conv3(self.conv2(self.conv1(x)))
        x = self.dropout(x.view(x.size(0), -1))
        return F.softplus(self.fc2(self.fc1(x)))


class MLP(nn.Module):
    """Three hidden layers of n_neurons (leaky ReLU), weights initialised N(0, std_init)."""

    def __init__(self, n_inputs = 12, n_neurons = 128, std_init = 0.5):
        super().__init__()
        self.dense1 = nn.Linear(n_inputs, n_neurons)
        self.dense2 = nn.Linear(n_neurons, n_neurons)
        self.dense3 = nn.Linear(n_neurons, n_neurons)
        self.output = nn.Linear(n_neurons, 1)
        for layer in (self.dense1, self.dense2, self.dense3, self.output):
            nn.init.normal_(layer.weight, mean = 0.0, std = std_init)

    def forward(self, x):
        x = F.leaky_relu(self.dense1(x))
        x = F.leaky_relu(self.dense2(x))
        x = F.leaky_relu(self.dense3(x))
        return F.softplus(self.output(x))


@register_model
class CNNType(ModelType):
    """The CNN on the cropped waveform."""
    name = 'CNN'
    min_points = 8        # it halves its input three times

    @classmethod
    def build(cls, metadata):
        return CNN(window(metadata))


@register_model
class MLPWaveType(ModelType):
    """An MLP on the cropped waveform."""
    name = 'MLPWAVE'
    settings = {'num_neurons': 16}

    @classmethod
    def build(cls, metadata):
        return MLP(n_inputs = window(metadata), n_neurons = metadata['num_neurons'])


@register_model
class MLPType(ModelType):
    """An MLP on the crop's moments."""
    name = 'MLP'
    features = 'moments'
    settings = {'num_neurons': 16, **MOMENT_SETTINGS}

    @classmethod
    def build(cls, metadata):
        return MLP(n_inputs = metadata['moments_order'], n_neurons = metadata['num_neurons'])


def _kan():
    try:
        from efficient_kan import KAN
    except ImportError:
        try:    # the repository cloned into the working directory
            from efficient_kan.src.efficient_kan import KAN
        except ImportError:
            raise ImportError('KAN models need efficient-kan: pip install git+https://github.com/Blealtan/efficient-kan.git'
                              ) from None
    return KAN


@register_model
class KANType(ModelType):
    """A KAN on the crop's moments (efficient-kan)."""
    name = 'KAN'
    features = 'moments'
    settings = {'kan_architecture': [3, 5, 1, 1], **MOMENT_SETTINGS}

    @classmethod
    def check(cls, cfg):
        order, arch = cfg.setting('moments_order'), cfg.setting('kan_architecture')
        if arch[0] != order:
            raise ValueError(f'The KAN reads {order} moments (moments_order), but kan_architecture starts with '
                             f'{arch[0]} inputs: make them equal.')
        _kan()

    @classmethod
    def build(cls, metadata):
        return _kan()(metadata.get('kan_architecture') or metadata['architecture'])   # 'architecture' before 0.3


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def build_model(metadata):
    """The network a checkpoint's metadata describes (its model_type's build)."""
    return model_type(metadata['model_type']).build(metadata)
