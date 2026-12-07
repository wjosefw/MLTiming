import numpy as np
import pytest

from mltiming.synthetic import make_copies, make_pulses   # noqa: F401  (tests import them from here)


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


@pytest.fixture
def real_pair_files(tmp_path):
    """train / val / test (N, M, 4) files: two synthetic detectors, each recorded twice (channels (0, 1) and
    (2, 3)), copy delays 1.13 and -0.87 ns."""
    files = {}
    for split, n, seed in (('train', 300, 1), ('val', 100, 2), ('test', 200, 3)):
        data = np.concatenate([make_copies(n, delay_ns = 1.13, seed = seed),
                               make_copies(n, delay_ns = -0.87, decay = 12.0, seed = seed + 10)], axis = -1)
        files[split] = str(tmp_path / f'real_{split}.npy')
        np.save(files[split], data)
    return files
