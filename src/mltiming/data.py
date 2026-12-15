"""Loading pulse files and picking detectors out of them.

A file holds one detector, shape (N, M), or several recorded together, shape (N, M, C): N events of
M samples, C channels. Everything downstream works on one detector at a time, (N, M); a coincidence
is two detectors whose rows are the same events.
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


@dataclass
class Detector:
    label: str          # 'ch{k}' for channel k of a multi-channel file, the file name for a one-detector file
    pulses: np.ndarray  # (N, M)


def detector_channels(nch, channels = None, where = ''):
    """
    The detectors of an array with `nch` channels, {name: channel}: the one place that says what the channels are.

    nch: None to check only the form (no data yet). channels: None, every channel, named ch0, ch1, ...; a list of
    channels, named the same way; or {name: channel} (the experiment file's `detectors`), as given.
    ValueError on a channel the data do not have, or a detector that is not one channel.
    """
    if isinstance(channels, dict):
        if not channels:
            raise ValueError(f'{where}detectors: no detectors')
        dets = {}
        for name, ch in channels.items():
            if isinstance(ch, bool) or not isinstance(ch, int):
                raise ValueError(f'{where}detector {name}: {ch!r}: a detector is one channel (a whole number, from 0)')
            dets[str(name)] = ch
    else:
        dets = {f'ch{c}': c for c in (range(nch) if channels is None else [int(c) for c in channels])}
    for name, c in dets.items():
        if c < 0 or (nch is not None and c >= nch):
            raise ValueError(f'{where}detector {name}: channel {c} does not exist (the data have {nch}, from 0)')
    return dets


def load_detectors(paths, channels = None):
    """
    The detectors in one or more pulse files, in order: each file's channels read by detector_channels, (N, M)
    pulses per detector. channels: None (every channel), or a list of channels.

    Labels: 'ch{k}' for channel k of a multi-channel file ('{file}_ch{k}' if several files are given), the file name
    without extension for a file of one detector.
    """
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    detectors = []
    for path in paths:
        data = as_channels(load_array(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        dets = detector_channels(data.shape[2], channels, f'{path}: ')
        one = len(dets) == 1 and (channels is None or data.shape[2] == 1)
        for name, ch in dets.items():
            label = stem if one else (name if len(paths) == 1 else f'{stem}_{name}')
            detectors.append(Detector(label, data[:, :, ch]))
    labels = [d.label for d in detectors]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Two detectors would share a label: {labels}. Give files different names.")
    return detectors


NORMALISED = (0.8, 1.25)   # the median maximum of max-normalised pulses (noise, the parabola vertex) lies in here


def check_pulses(pulses, name = 'pulses', n_check = 2000):
    """
    Check that pulses look as MLTiming expects: (N, M), some pulses, finite, positive and normalised to their
    maximum (the crop threshold is a fraction of it). Raises ValueError on another shape, if there are none, on non-finite
    values, if the pulses look negative (flip their sign first), or not normalised (median maximum outside
    NORMALISED).
    """
    if np.ndim(pulses) != 2:
        raise ValueError(f"{name}: expected pulses (N, M), one detector's; got shape {np.shape(pulses)}.")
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
