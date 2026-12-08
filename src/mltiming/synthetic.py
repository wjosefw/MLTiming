"""Synthetic scintillation-like pulses: to try MLTiming without data, and for its tests.

    python -m mltiming.synthetic example_data

writes, with a known CTR (0.2 ns sampling, 0.1 ns jitter per detector: 333 ps for perfect timing):

  events.npy, experiment.yaml   raw events of two detectors (amplitudes from a photopeak and a Compton continuum)
                                and their experiment file (40 epochs):
      mltiming prepare example_data/experiment.yaml
      mltiming train example_data/experiment.yaml
      mltiming infer example_data/experiment.yaml
  coinc_{train,val,test}.npz    coincidences of two detectors, (N, M, 2), max-normalised, with their time step
                                recorded: the quickstart notebook's, for the Python functions
"""
import os
import sys

import numpy as np

from .preprocessing import normalize_by_max


def _shape(dt, rise, decay, onset):
    return (1 - np.exp(-dt / rise)) ** onset * np.exp(-dt / decay)


def make_pulses(n, m = 200, time_step = 0.2, rise = 1.0, decay = 20.0, noise = 0.003, seed = 0, onset = 1, start = None):
    """Max-normalised pulses (N, M): a rising exponential edge (to the power `onset`: > 1 gives a gradual foot, like
    real pulses) times a decay (ns), starting at `start` (ns, (N,); default random in 20-30 ns), plus white noise of
    sd `noise` (fraction of the maximum)."""
    rng = np.random.default_rng(seed)
    t = np.arange(m) * time_step
    t0 = rng.uniform(20, 30, n) if start is None else np.asarray(start, dtype = float)
    dt = np.clip(t[None, :] - t0[:, None], 0, None)
    pulses = _shape(dt, rise, decay, onset) + noise * rng.standard_normal((n, m))
    return normalize_by_max(pulses.astype(np.float32))


def make_copies(n, m = 200, time_step = 0.2, delay_ns = 1.13, rise = 1.0, decay = 20.0, noise = 0.003, seed = 0):
    """Real-pair records (N, M, 2): each pulse (as make_pulses) recorded twice, the copy `delay_ns` later (any value,
    not only whole samples), each record with its own white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(m) * time_step
    t0 = rng.uniform(20, 30, n)
    records = []
    for d in (0.0, delay_ns):
        dt = np.clip(t[None, :] - t0[:, None] - d, 0, None)
        records.append(_shape(dt, rise, decay, 1) + noise * rng.standard_normal((n, m)))
    return normalize_by_max(np.stack(records, axis = -1).astype(np.float32))


def make_coincidences(n, sigma_ns = 0.1, m = 200, time_step = 0.2, seed = 0, **shape):
    """Coincidences of two detectors (N, M, 2): one random start per event, each detector's pulse (make_pulses,
    `shape` its keywords) delayed by its own Gaussian jitter of sd `sigma_ns`. The CTR of perfect timing is then
    2.35482 * sqrt(2) * sigma_ns (333 ps by default); noise and sampling add to it."""
    rng = np.random.default_rng(seed)
    start = rng.uniform(20, 30, n)
    return np.stack([make_pulses(n, m, time_step, seed = seed + 1 + k, start = start + rng.normal(0, sigma_ns, n), **shape)
                     for k in range(2)], axis = -1)


def make_events(n, sigma_ns = 0.1, m = 200, time_step = 0.2, seed = 0, photopeak = 0.6, resolution = 0.1, **shape):
    """Raw events of two detectors (N, M, 2), as make_coincidences but not normalised: each pulse scaled by its
    amplitude, from a photopeak (a share `photopeak` of the events, at 1, Gaussian of FWHM `resolution`) or a flat
    Compton continuum (0.1 to 0.75), each detector on its own. Positive and baseline-subtracted, as prepare wants."""
    rng = np.random.default_rng(seed + 100)
    x = make_coincidences(n, sigma_ns, m, time_step, seed, **shape)
    peak = rng.random((n, 2)) < photopeak
    amp = np.where(peak, rng.normal(1, resolution / 2.35482, (n, 2)), rng.uniform(0.1, 0.75, (n, 2)))
    return (x * amp[:, None, :]).astype(np.float32)


def write_example(directory, n_train = 3000, n_val = 1000, n_test = 5000, n_events = 40000, time_step = 0.2,
                  sigma_ns = 0.1):
    """The example files in `directory` (module docstring): make_coincidences with a gradual foot (onset 2) and its
    time step, make_events and its experiment.yaml. Returns the paths."""
    os.makedirs(directory, exist_ok = True)
    paths = {}
    for k, (split, n) in enumerate((('train', n_train), ('val', n_val), ('test', n_test))):
        paths[split] = os.path.join(directory, f'coinc_{split}.npz')
        np.savez(paths[split], data = make_coincidences(n, sigma_ns, time_step = time_step, seed = 10 * k, onset = 2),
                 time_step = time_step)
    paths['events'] = os.path.join(directory, 'events.npy')
    np.save(paths['events'], make_events(n_events, sigma_ns, m = 500, time_step = time_step, seed = 40, onset = 2))   # 100 ns: the whole decay
    paths['experiment'] = os.path.join(directory, 'experiment.yaml')
    with open(paths['experiment'], 'w') as f:
        f.write(f'# the example\'s experiment file (`mltiming config` lists every setting)\ndata: events.npy\nout: prepared\n'
                f'time_step: {time_step:g}\npairs: virtual\ndetectors: {{A: 0, B: 1}}\nn_train: {n_train}\nn_val: {n_val}\nepochs: 40\n')
    return paths


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    paths = write_example(sys.argv[1])
    print('Wrote', ', '.join(paths.values()), '(0.2 ns; CTR of perfect timing 333 ps)')
    print(__doc__[__doc__.index('writes'):])
