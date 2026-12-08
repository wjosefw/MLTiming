"""Loading pulse files and picking detectors out of them.

A file holds one detector, shape (N, M), or several recorded together, shape (N, M, C): N events of
M samples, C channels. Everything downstream works on one detector at a time, (N, M); a coincidence
is two detectors whose rows are the same events.

For real-pair training each detector is recorded twice (its signal split, e.g. with a cable delay):
its channels come in pairs, the timed channel then its copy, and a detector is (N, M, 2). An (N, M, 4)
file holds two such detectors, channels (0, 1) and (2, 3) by default.

A .npz file may also record its sampling step (ns) as a scalar `time_step` beside `data`: training then needs no
time step in the config, and inference checks it against the checkpoint.
"""
import os
from dataclasses import dataclass

import numpy as np


def load_array(path, key = 'data'):
    """Array in a .npy file, or under `key` in a .npz file."""
    if str(path).endswith('.npz'):
        with np.load(path) as f:
            if key not in f:
                raise KeyError(f"{path} has no array '{key}' (it has: {', '.join(f.files)}).")
            return f[key]
    return np.load(path)


def file_time_step(paths):
    """The sampling step (ns) the pulse files record: a scalar `time_step` in a .npz file, beside its `data`. None if
    none of them records one; ValueError if they disagree (files sampled at different rates)."""
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    steps = {}
    for path in paths:
        if str(path).endswith('.npz'):
            with np.load(path) as f:
                if 'time_step' in f:
                    steps[str(path)] = float(f['time_step'])
    if len(set(steps.values())) > 1:
        raise ValueError('The pulse files record different time steps: '
                         + ', '.join(f'{p}: {v:g} ns' for p, v in steps.items()))
    return next(iter(steps.values()), None)


def same_time_step(a, b):
    return abs(a - b) <= 1e-6 * max(abs(a), abs(b))


def as_channels(data):
    """(N, M) -> (N, M, 1); (N, M, C) unchanged."""
    data = np.asarray(data)
    if data.ndim == 2:
        return data[:, :, None]
    if data.ndim == 3:
        return data
    raise ValueError(f"Expected pulses of shape (N, M) or (N, M, C), got {data.shape}.")


def select_channel(data, channel = None):
    """One detector's pulses (N, M): `data` itself if it is (N, M), else its channel `channel`
    (required when the data has several channels)."""
    data = as_channels(data)
    if data.shape[2] == 1 and channel in (None, 0):
        return data[:, :, 0]
    if channel is None:
        raise ValueError(f"The data has {data.shape[2]} channels: choose one (channel 0 to {data.shape[2] - 1}).")
    if not 0 <= channel < data.shape[2]:
        raise ValueError(f"Channel {channel} does not exist: the data has {data.shape[2]} channel(s).")
    return data[:, :, channel]


@dataclass
class Detector:
    label: str          # 'ch{k}' for channel k of a multi-channel file, the file name for a one-detector file
    pulses: np.ndarray  # (N, M); for real pairs (N, M, 2): the timed channel, then its copy


def load_detectors(paths, channels = None, pairs = 'virtual'):
    """
    The detectors in one or more pulse files, in order.

    Virtual pairs (one record per detector): a (N, M) file is one detector; a (N, M, C) file gives its
    channels `channels` (all of them if None).
    Real pairs (two records per detector, pairs = 'real', or any pair generator with `recorded_copy`): a (N, M, C)
    file gives its channels `channels` (all of them if None) read in groups, timed channel first: (0, 1), (2, 3),
    ... by default; e.g. channels [1, 0] times on channel 1 with channel 0 as its copy. A (N, M, 2) file with the
    default channels is one detector.

    Labels: 'ch{k}' for (timed) channel k of a multi-channel file ('{file}_ch{k}' if several files
    are given), the file name without extension for a one-detector file.
    """
    from .pairs import pair_type
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    detectors = []
    for path in paths:
        data = as_channels(load_array(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        k = 2 if pair_type(pairs).recorded_copy else 1
        if k > 1:
            chans = list(range(data.shape[2]) if channels is None else channels)
            if data.shape[2] < k or len(chans) % k:
                raise ValueError(f"{path}: {pairs} pairs need {k} channels per detector (the timed one first); the file "
                                 f"has {data.shape[2]} channel(s), channels {chans}.")
            for c in chans:
                select_channel(data, c)                                   # range check
            for g in range(0, len(chans), k):
                t = chans[g]
                one = data.shape[2] == k and channels is None
                label = stem if one else (f'ch{t}' if len(paths) == 1 else f'{stem}_ch{t}')
                detectors.append(Detector(label, data[:, :, chans[g:g + k]]))
            continue
        if data.shape[2] == 1:
            detectors.append(Detector(stem, data[:, :, 0]))
            continue
        for k in (range(data.shape[2]) if channels is None else channels):
            label = f'ch{k}' if len(paths) == 1 else f'{stem}_ch{k}'
            detectors.append(Detector(label, select_channel(data, k)))
    labels = [d.label for d in detectors]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Two detectors would share a label: {labels}. Give files different names.")
    return detectors


NORMALISED = (0.8, 1.25)   # the median maximum of max-normalised pulses (noise, the parabola vertex) lies in here


def check_pulses(pulses, name = 'pulses', n_check = 2000):
    """
    Check that pulses look as MLTiming expects: some pulses, finite, positive and normalised to their
    maximum (the crop threshold is a fraction of it). Raises ValueError if there are none, on non-finite
    values, if the pulses look negative (flip their sign first), or not normalised (median maximum outside
    NORMALISED).
    """
    if np.ndim(pulses) == 3:                     # real pairs: each record on its own
        for k in range(np.shape(pulses)[2]):
            check_pulses(pulses[:, :, k], f'{name}, record {k}', n_check)
        return
    if len(pulses) == 0:
        raise ValueError(f"{name}: no pulses (an empty array).")
    x = np.asarray(pulses[:n_check], dtype = np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name}: non-finite values (NaN or inf) in the pulses.")
    peak, low = np.median(x.max(axis = 1)), np.median(x.min(axis = 1))
    if -low > peak:
        raise ValueError(f"{name}: the pulses look negative (median minimum {low:.3g}, maximum {peak:.3g}). "
                         "MLTiming expects positive, baseline-subtracted pulses normalised to their maximum: "
                         "flip their sign (and subtract the baseline) first.")
    if not NORMALISED[0] < peak < NORMALISED[1]:
        raise ValueError(f"{name}: the pulses do not look normalised to their maximum (median maximum {peak:.3g}): "
                         "MLTiming times a fixed fraction of the maximum. Normalise them first, e.g. with "
                         "mltiming.preprocessing.normalize_by_max (mltiming prepare does it).")
