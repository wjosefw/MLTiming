"""Loading pulse files and picking detectors out of them.

A file holds one detector, shape (N, M), or several recorded together, shape (N, M, C): N events of
M samples, C channels. Everything downstream works on one detector at a time, (N, M); a coincidence
is two detectors whose rows are the same events.

For real-pair training each detector is recorded twice (its signal split, e.g. with a cable delay):
its channels come in pairs, the timed channel then its copy, and a detector is (N, M, 2). An (N, M, 4)
file holds two such detectors, channels (0, 1) and (2, 3) by default (detector_channels).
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


def detector_channels(nch, copies, channels = None, where = ''):
    """
    The detectors of an array with `nch` channels: {name: channel}, or {name: [timed, copy]} when each pulse has a
    recorded copy (`copies`, real pairs). The one place that says what the channels are.

    channels: None, every channel, read one per detector, or with copies in twos, timed then copy: (0, 1), (2, 3), ...
    named after the (timed) channel, ch0, ch1, ... (ch0, ch2, ... with copies); a list of channels, read the same
    way; or {name: channel or [timed, copy]} (the experiment file's `detectors`), as given.
    ValueError on a channel the data do not have, a mix of one-channel and [timed, copy] detectors, and, with copies,
    a detector without one (an odd number of channels).
    """
    if isinstance(channels, dict):
        dets = {str(k): (list(v) if isinstance(v, (list, tuple)) else int(v)) for k, v in channels.items()}
    else:
        chans = list(range(nch)) if channels is None else [int(c) for c in channels]
        if copies and len(chans) % 2:
            raise ValueError(f"{where}{len(chans)} channel{'s' * (len(chans) != 1)}, but real pairs read the channels "
                             'in twos (timed, copy): give the detectors as {name: [timed, copy]}')
        dets = ({f'ch{chans[i]}': chans[i:i + 2] for i in range(0, len(chans), 2)} if copies else
                {f'ch{c}': c for c in chans})
    if len({isinstance(v, list) for v in dets.values()}) > 1:
        raise ValueError(f'{where}detectors: all single channels, or all [timed, copy] pairs (real pairs)')
    for name, ch in dets.items():
        if isinstance(ch, list) and len(ch) != 2:
            raise ValueError(f'{where}detector {name}: {ch}: a detector is one channel, or [timed, copy]')
        if copies and not isinstance(ch, list):
            raise ValueError(f'{where}real pairs need each detector\'s recorded copy: detectors as '
                             '{name: [timed, copy]}')
        for c in (ch if isinstance(ch, list) else [ch]):
            if not 0 <= c < nch:
                raise ValueError(f'{where}detector {name}: channel {c} does not exist (the data have {nch}, from 0)')
    return dets


def load_detectors(paths, channels = None, pairs = 'virtual'):
    """
    The detectors in one or more pulse files, in order: each file's channels read by detector_channels, (N, M)
    pulses per detector, or (N, M, 2) [timed, copy] records for pairs with a recorded copy (pairs = 'real').
    channels: None (every channel), or a list of channels (with copies: in twos, timed first, e.g. [1, 0]).

    Labels: 'ch{k}' for (timed) channel k of a multi-channel file ('{file}_ch{k}' if several files are given), the
    file name without extension for a file of one detector.
    """
    from .pairs import pair_type
    copies = pair_type(pairs).recorded_copy
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    detectors = []
    for path in paths:
        data = as_channels(load_array(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        dets = detector_channels(data.shape[2], copies, channels, f'{path}: ')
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
