"""Training settings: defaults here, overridden by a YAML file (configs/default.yaml) and command-line flags."""
import math
from dataclasses import dataclass, field, fields

import yaml


@dataclass
class Config:
    # Data
    time_step: float = 0.2            # sampling step of your data (ns)

    # Crop and virtual pairs. None (default): measured on each detector's training pulses
    # (preprocessing.window_from_singles: the crop keeps ~4 baseline samples before the pulse leaves the noise
    # and ends at ~30 % of the edge; the delay keeps every copy's edge above the noise). Set them to override.
    threshold: float = 0.1            # crop reference: crossing of this fraction of the maximum
    before_ns: float = None           # kept before the crossing
    after_ns: float = None            # kept after it
    max_delay_ns: float = None        # max delay of each virtual-pair member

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
        return None if self.before_ns is None else math.ceil(self.before_ns / self.time_step - 1e-9)

    @property
    def after(self):
        """Crop samples from the edge sample on, if after_ns is set (None: measured at training)."""
        return None if self.after_ns is None else math.ceil(self.after_ns / self.time_step - 1e-9)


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
    return Config(**values)
