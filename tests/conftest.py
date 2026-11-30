import numpy as np
import pytest

from mltiming.preprocessing import normalize_by_max


def make_pulses(n, m = 200, time_step = 0.2, rise = 1.0, decay = 20.0, noise = 0.003, seed = 0, onset = 1):
    """Synthetic max-normalised scintillation-like pulses (N, M): a rising exponential edge (to the power
    `onset`: > 1 gives a gradual foot, like real pulses) times a decay, starting at a random time in 20-30 ns,
    plus white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(m) * time_step
    t0 = rng.uniform(20, 30, n)
    dt = np.clip(t[None, :] - t0[:, None], 0, None)
    pulses = (1 - np.exp(-dt / rise)) ** onset * np.exp(-dt / decay) + noise * rng.standard_normal((n, m))
    return normalize_by_max(pulses.astype(np.float32))


def delay(pulses, k):
    """Pulses (N, M) delayed by k whole samples, zeros moving in."""
    return np.pad(pulses, ((0, 0), (k, 0)))[:, :pulses.shape[1]]


@pytest.fixture
def pulses():
    return make_pulses(400)


@pytest.fixture
def coincidence_files(tmp_path):
    """train / val / test (N, M, 2) files of two independent synthetic detectors."""
    files = {}
    for split, n, seed in (('train', 300, 1), ('val', 100, 2), ('test', 200, 3)):
        data = np.stack([make_pulses(n, seed = seed), make_pulses(n, decay = 12.0, seed = seed + 10)], axis = -1)
        files[split] = str(tmp_path / f'coinc_{split}.npy')
        np.save(files[split], data)
    return files
