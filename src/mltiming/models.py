"""The networks: a CNN and an MLP on the cropped waveform (or an MLP / KAN on its moments)."""
import torch.nn as nn
import torch.nn.functional as F

MODEL_TYPES = ('CNN', 'MLPWAVE', 'MLP', 'KAN')
CNN_MIN_POINTS = 8        # the CNN halves its input three times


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


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def build_model(metadata):
    """The model a checkpoint's metadata describes: model_type 'CNN' (on the cropped waveform),
    'MLPWAVE' (an MLP on the cropped waveform), 'MLP' (an MLP on the moments) or 'KAN' (a KAN on the
    moments; needs efficient-kan, see the README)."""
    model_type = metadata['model_type']
    window = int(metadata['before_samples'] + metadata['after_samples'])
    if model_type == 'CNN':
        return CNN(window)
    if model_type == 'MLPWAVE':
        return MLP(n_inputs = window, n_neurons = metadata['num_neurons'])
    if model_type == 'MLP':
        return MLP(n_inputs = metadata['moments_order'], n_neurons = metadata['num_neurons'])
    if model_type == 'KAN':
        try:
            from efficient_kan import KAN
        except ImportError:
            try:    # the repository cloned into the working directory
                from efficient_kan.src.efficient_kan import KAN
            except ImportError as e:
                raise ImportError("KAN models need efficient-kan: "
                                  "pip install git+https://github.com/Blealtan/efficient-kan.git") from e
        return KAN(metadata['architecture'])
    raise ValueError(f"Unsupported model_type: {model_type}. Use one of {', '.join(MODEL_TYPES)}.")
