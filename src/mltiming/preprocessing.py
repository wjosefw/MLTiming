"""Pulse preprocessing: peak normalisation, threshold crossing, cropping, virtual pairs and moments.

Pulses are arrays of shape (N, M): N events of M samples, positive, baseline-subtracted and
normalised to their maximum (see `normalize_by_max`).
"""
import numpy as np


def normalize_by_max(pulses, fit_samples = 5):
    """
    Normalise each pulse by its maximum: the vertex of a parabola least-squares fitted to the
    fit_samples samples centred on the highest one (the highest sample itself where the fit has no
    maximum within those samples).

    pulses: (N, M) or (N, M, C). fit_samples: odd, at least 1 (1: the highest sample). From the
    highest sample alone up to 15 samples timing is the same, while the 60 samples once used here
    cost ~1 ps CTR. Returns the normalised pulses, same shape and dtype.
    """
    if fit_samples < 1 or fit_samples % 2 == 0:
        raise ValueError(f"`fit_samples` must be odd and at least 1 (got {fit_samples}).")
    squeeze = np.ndim(pulses) == 2
    x = np.asarray(pulses, dtype = np.float64)
    if squeeze:
        x = x[:, :, None]
    peak = x.max(axis = 1)                                     # (N, C)
    if fit_samples >= 3:
        half = fit_samples // 2
        k = np.arange(-half, half + 1)
        idx = np.clip(x.argmax(axis = 1)[:, None, :] + k[None, :, None], 0, x.shape[1] - 1)
        v = np.take_along_axis(x, idx, axis = 1)               # (N, fit_samples, C)
        design = np.stack([k ** 2, k, np.ones_like(k)], axis = 1).astype(np.float64)
        a, b, c = np.einsum('pk,nkc->pnc', np.linalg.pinv(design), v)
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            vertex = c - b ** 2 / (4 * a)
            inside = np.abs(b / (2 * a)) <= half               # the vertex lies within the fitted samples
        peak = np.where((a < 0) & inside & np.isfinite(vertex), vertex, peak)
    out = x / peak[:, None, :]
    return (out[:, :, 0] if squeeze else out).astype(np.asarray(pulses).dtype)


def simpson_integral(y, h):
    """Integral of each row of y (N, M) by Simpson's rule, sample spacing h."""
    n = y.shape[1]
    integral = y[:, 0] + y[:, -1]
    integral += 4 * np.sum(y[:, np.arange(1, n, 2)], axis = 1)
    integral += 2 * np.sum(y[:, np.arange(2, n - 1, 2)], axis = 1)
    return integral * h / 3


def threshold_crossing(pulses, threshold, anchor = 0.5):
    """
    Where each pulse crosses `threshold` on its rising edge, in samples (fractional, linearly
    interpolated), by the anchor rule: from the first sample above max(threshold, anchor * maximum),
    back to the last sample at or below the threshold. Baseline noise that crosses the threshold
    but never reaches the anchor level cannot fire it. NaN for a pulse with no such crossing.

    pulses: (N, M) or one pulse (M,). Returns (N,) or a float.
    """
    if not 0 < anchor < 1:
        raise ValueError(f"`anchor` must be a fraction of the maximum, 0 < anchor < 1 (got {anchor}).")
    x = np.atleast_2d(np.asarray(pulses))
    n, m = x.shape
    rows, samples = np.arange(n), np.arange(m)
    level = np.maximum(threshold, anchor * x.max(axis = 1))
    above = x > level[:, None]
    anchor_idx = above.argmax(axis = 1)
    below = (x <= threshold) & (samples[None, :] < anchor_idx[:, None])
    last_below = np.where(below, samples[None, :], -1).max(axis = 1)
    valid = above[rows, anchor_idx] & (last_below >= 0)
    k = np.clip(last_below, 0, m - 2)
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        cross = k + (threshold - x[rows, k]) / (x[rows, k + 1] - x[rows, k])
    cross = np.where(valid, cross, np.nan)
    return cross if np.ndim(pulses) == 2 else float(cross[0])


def crop_pulses(pulses, threshold = 0.1, before = 8, after = 5, anchor = 0.5):
    """
    Crop each pulse around its rising edge.

    The reference of each pulse is its edge sample: the last sample at or below `threshold` before
    the rising edge crosses it (anchor rule, `threshold_crossing`). The crop keeps `before` samples
    before the edge sample and `after` from it on, so the edge sample is always at crop index
    `before`; samples beyond the record are 0.

    The network is trained on time differences only, so its output is a time up to a constant of its
    own. t + time_step * edge puts the output t of a crop back on the record (up to that constant).

    pulses: (N, M). Returns crops (N, before + after) float32 and the edge sample of each pulse (N,) int64.
    """
    pulses = np.asarray(pulses)
    if pulses.ndim != 2:
        raise ValueError(f"`pulses` must have shape (N, M), got {pulses.shape}.")
    n, m = pulses.shape

    # Edge sample: threshold_crossing interpolates between it and the next one, so its floor is that sample
    cross = threshold_crossing(pulses, threshold, anchor = anchor)
    if np.isnan(cross).any():
        missing = np.flatnonzero(np.isnan(cross))
        raise ValueError(f"{len(missing)} pulse(s) never cross the threshold {threshold} on a rising edge "
                         f"(first: index {missing[0]}). Are the pulses positive and normalised to their maximum?")
    edge = np.floor(cross).astype(np.int64)

    pos = (edge - int(before))[:, None] + np.arange(int(before) + int(after))[None, :]
    inside = (pos >= 0) & (pos < m)
    gathered = pulses[np.arange(n)[:, None], np.clip(pos, 0, max(m - 1, 0))]
    return np.where(inside, gathered, 0).astype(np.float32), edge


def virtual_pairs(pulses, edges, before, after, time_step, max_delay = 1.0):
    """
    Virtual coincidence pairs for pairwise training, cut from the full waveforms.

    Each pair holds two copies of the same pulse, each delayed by its own random whole number of
    samples (uniform in 0..max_delay ns, rounded to the sampling grid); the label is the difference
    of the two delays, d0 - d1 (ns). The copies are cut with the crop of `crop_pulses` (`before`
    samples before the edge sample, `after` from it on), so the samples that move into the crop are
    the real ones that precede it. Pulses arrive at random sub-sample phases already, so
    whole-sample delays need no interpolation. Samples outside the record are 0. Draws from
    numpy's global random state (seeded by `training.set_seed`).

    pulses: full waveforms (N, M); edges: edge sample of each pulse (N,), from crop_pulses.
    Returns pairs (N, before + after, 2) float32 and labels (N,) float32.
    """
    pulses = np.asarray(pulses, dtype = np.float32)
    n, m = pulses.shape
    shifts = np.rint(np.random.uniform(0, max_delay, size = (n, 2)) / time_step).astype(np.int64)
    starts = np.asarray(edges, dtype = np.int64) - before
    pos = starts[:, None, None] + np.arange(before + after)[None, :, None] - shifts[:, None, :]
    inside = (pos >= 0) & (pos < m)
    pairs = np.where(inside, pulses[np.arange(n)[:, None, None], np.clip(pos, 0, m - 1)], 0).astype(np.float32)
    labels = ((shifts[:, 0] - shifts[:, 1]) * time_step).astype(np.float32)
    return pairs, labels


def edge_level_seen(pulses, time_step, after, max_delay, threshold = 0.1, n_max = 20000, seed = 0):
    """
    How far up the rising edge the network sees: the median pulse amplitude (fraction of the
    maximum) reached at the mean time left visible after the threshold crossing, over virtual-pair
    members (whole-sample delays).

    The window and delay worked best where this is about 0.15-0.18 (a window ending ~1.0-1.2 ns
    after the 10 % crossing, delays up to ~1 ns, for LaBr3 + PMT pulses at 0.133, 0.2 and 0.4 ns
    sampling). Use it to choose `after` / `max_delay` for pulses of another shape.
    pulses: max-normalised full waveforms (N, M).
    """
    x = np.asarray(pulses[:n_max], dtype = np.float64)
    cross = threshold_crossing(x, threshold)                  # in samples, as the crop (anchor rule)
    x, cross = x[np.isfinite(cross)], cross[np.isfinite(cross)]
    rows = np.arange(len(x))
    frac = cross - np.floor(cross)                            # crossing past the edge sample
    t = np.arange(0, 3, 0.01)                                 # ns after the crossing
    pos = np.minimum(cross[:, None] + t[None] / time_step, x.shape[1] - 1.001)
    k = np.floor(pos).astype(int)
    edge = np.median(x[rows[:, None], k] * (1 - (pos - k)) + x[rows[:, None], k + 1] * (pos - k), 0)
    rng = np.random.default_rng(seed)
    shifts = np.rint(rng.uniform(0, max_delay, (20, len(frac))) / time_step)
    visible = time_step * np.mean(np.clip(after - 1 - frac - shifts, 0, None))
    return float(np.interp(visible, t, edge))


def moments(pulses, order = 4):
    """
    Moments of each pulse: sum over time of pulse * t**k, k = 0 .. order - 1, with t the sample
    times rescaled to [0, 1].

    pulses: (N, M, C). Returns (N, order, C).
    """
    pulses = np.asarray(pulses, dtype = np.float64)
    t = np.linspace(0, 1, pulses.shape[1])
    return np.einsum('ntc,tk->nkc', pulses, t[:, None] ** np.arange(order))


def normalize(data, method = 'min-max'):
    """
    Normalise features per feature by statistics of the data (of channel 0 for (N, F, C) data,
    applied to every channel): 'min-max' to [0, 1] by (min, max), 'standardization' by (mean, std).

    data: (N, F) or (N, F, C). Returns the normalised data (same shape) and the params, a tuple of
    two (F,) arrays for `apply_normalization`.
    """
    if method not in ('min-max', 'standardization'):
        raise ValueError("Invalid method. Choose from 'min-max' or 'standardization'.")
    ref = data if data.ndim == 2 else data[:, :, 0]
    params = (ref.min(axis = 0), ref.max(axis = 0)) if method == 'min-max' else (ref.mean(axis = 0), ref.std(axis = 0))
    return apply_normalization(data, params, method = method), params


def apply_normalization(data, params, method = 'min-max'):
    """
    Normalise data (N, F) or (N, F, C) by the params of `normalize` (every channel alike):
    (data - min) / (max - min) for 'min-max', (data - mean) / std for 'standardization'.
    """
    if method not in ('min-max', 'standardization'):
        raise ValueError("Invalid method. Choose from 'min-max' or 'standardization'.")
    if not isinstance(params, tuple) or len(params) != 2:
        raise ValueError("Params must be a tuple with two elements.")
    a, b = (np.asarray(p, dtype = np.float64) for p in params)
    if len(a) != data.shape[1] or len(b) != data.shape[1]:
        raise ValueError("Length of params[0] and params[1] must match the second dimension (axis = 1) of data.")
    if data.ndim == 3:
        a, b = a[:, None], b[:, None]
    return (data - a) / (b - a if method == 'min-max' else b)
