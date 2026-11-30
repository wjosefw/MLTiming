"""Training settings: defaults here, overridden by a YAML file (configs/default.yaml) and command-line flags."""
import math
from dataclasses import asdict, dataclass, field, fields

import yaml


@dataclass
class Config:
    # Data
    time_step: float = 0.2            # sampling step of your data (ns)

    # Crop and virtual pairs, in ns: they carry over to another sampling rate in ns, not in samples.
    # The network should see the rising edge up to ~15-18 % of the maximum; training prints the level for your data.
    threshold: float = 0.1            # crop reference: crossing of this fraction of the maximum
    before_ns: float = 1.6            # kept before the crossing (at least ~1.6 ns)
    after_ns: float = 1.0             # kept after it (~1.0-1.2 ns)
    max_delay_ns: float = 1.0         # max delay of each virtual-pair member, comparable to after_ns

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
        """Crop samples before the edge sample (8 at 0.2 ns)."""
        return math.ceil(self.before_ns / self.time_step - 1e-9)

    @property
    def after(self):
        """Crop samples from the edge sample on (5 at 0.2 ns)."""
        return math.ceil(self.after_ns / self.time_step - 1e-9)

    def to_dict(self):
        return asdict(self)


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
