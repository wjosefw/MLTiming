"""Loading the events and picking detectors out of them.

The events are one NumPy array: (N, M) for one detector, or (N, M, C) for several recorded together, N events of
M samples, C channels. Everything downstream works on one detector at a time, (N, M); a coincidence is two detectors
whose rows are the same events.
"""
import numpy as np


def open_events(path):
    """The events (N, M, C) at `path`: .npy (memory-mapped, only the events used are read) or .npz (key 'data'). An
    (N, M) array is one channel, (N, M, 1)."""
    path = str(path)
    if path.endswith('.npy'):
        x = np.load(path, mmap_mode='r')
    elif path.endswith('.npz'):
        with np.load(path) as f:
            if 'data' not in f:
                raise ValueError(f"{path}: no 'data' array (the events)")
            x = f['data']
    else:
        raise ValueError(f"{path}: the events must be a NumPy array, .npy or .npz (key 'data'), events x samples x "
                         'channels; save other formats with numpy first')
    if x.ndim == 2:
        x = x[:, :, None]
    if x.ndim != 3:
        raise ValueError(f'{path}: expected (N, M) or (N, M, C) events, got {x.shape}')
    return x


def same_time_step(a, b):
    return abs(a - b) <= 1e-6 * max(abs(a), abs(b))


def detector_channels(channels, nch = None, where = ''):
    """
    The experiment file's `detectors`, {name: channel}, checked: each detector one channel (a whole number from 0), no
    channel twice, and, if `nch` (the channels of the data) is given, one the data have. ValueError otherwise.
    """
    if not isinstance(channels, dict) or not channels:
        raise ValueError(f'{where}detectors: the channel of each detector, {{A: 0, B: 1}}')
    dets = {}
    for name, ch in channels.items():
        if isinstance(ch, bool) or not isinstance(ch, int):
            raise ValueError(f'{where}detector {name}: {ch!r}: a detector is one channel (a whole number, from 0)')
        if ch < 0 or (nch is not None and ch >= nch):
            raise ValueError(f'{where}detector {name}: channel {ch} does not exist (the data have {nch}, from 0)')
        if ch in dets.values():
            raise ValueError(f'{where}detectors: channel {ch} is given twice ({list(dets)[list(dets.values()).index(ch)]} '
                             f'and {name}): each detector is its own channel')
        dets[str(name)] = ch
    return dets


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
