"""Pulse preprocessing: peak normalisation, threshold crossing, cropping, virtual and real pairs, moments.

Pulses are arrays of shape (N, M): N events of M samples, positive, baseline-subtracted and
normalised to their maximum (see `normalize_by_max`). Real pairs need a second record of the same
pulses (a copy, e.g. through a cable delay), also (N, M), row i the same event.
"""
import warnings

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



COPY_DELAY_LEVELS = (0.05, 0.10, 0.20)   # where the copy delay is checked: the part of the edge that is timed


def copy_delay(pulses, copies, time_step, level = 0.1):
    """
    Delay of a detector's copy after its timed channel (ns, either sign), as the data show it at one level:
    the median over events of the difference of their `level` crossings (anchor rule), copy minus timed.
    A pure time offset gives the same value at every level; a copy whose edge has another shape does not.
    pulses, copies: (N, M), row i the same event.
    """
    d = threshold_crossing(copies, level) - threshold_crossing(pulses, level)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        raise ValueError(f'No event crosses {100 * level:g} % on both channels: are the copies the same pulses?')
    return float(np.median(d)) * time_step


def real_pairs(pulses, copies, edges, before, after, time_step, max_delay = 1.0, delay_ns = 0.0):
    """
    Real pairs for pairwise training: member 0 cut from the timed record, member 1 from its copy (the same
    pulse recorded again, with its own electronic noise, `delay_ns` later; either sign). Each member is
    further delayed by its own random whole number of samples, exactly as in `virtual_pairs`.

    Both members are cut with the crop of `crop_pulses` at the timed pulse's edge sample, member 1 offset by
    the copy delay rounded to whole samples, so both see the edge where a virtual pair would. The label is
    the time difference of the two members in crop time: (s0 - s1 + offset) * time_step - delay_ns, which is
    exact whatever the delay (whole samples or not). Samples outside the record are 0. Draws from numpy's
    global random state (seeded by `training.set_seed`).

    pulses, copies: full waveforms (N, M); edges: edge sample of each timed pulse (N,), from crop_pulses.
    Returns pairs (N, before + after, 2) float32 and labels (N,) float32.
    """
    rec = np.stack([np.asarray(pulses, dtype = np.float32), np.asarray(copies, dtype = np.float32)], axis = 2)
    n, m, _ = rec.shape
    offset = int(round(delay_ns / time_step))
    shifts = np.rint(np.random.uniform(0, max_delay, size = (n, 2)) / time_step).astype(np.int64)
    starts = np.asarray(edges, dtype = np.int64)[:, None] - before + np.array([0, offset])[None, :]
    pos = starts[:, None, :] + np.arange(before + after)[None, :, None] - shifts[:, None, :]
    inside = (pos >= 0) & (pos < m)
    pairs = rec[np.arange(n)[:, None, None], np.clip(pos, 0, m - 1), np.arange(2)[None, None, :]]
    pairs = np.where(inside, pairs, 0).astype(np.float32)
    labels = ((shifts[:, 0] - shifts[:, 1] + offset) * time_step - delay_ns).astype(np.float32)
    return pairs, labels

# Window rules: the crop and the virtual-pair delays measured on each detector's own training singles.
NOISE_SIGMAS = 3          # a pulse "leaves the noise" where its edge reaches this many baseline sd
BASELINE_SAMPLES = 4      # crop start: the median pulse keeps this many baseline samples before that point
CROP_END_LEVEL = 0.30     # crop end: the median undelayed crop ends nearest this fraction of the maximum
DELAY_LEVEL = 0.05        # max delay: the most-delayed copy still shows the edge up to this fraction of the maximum
                          # (the timing level), or up to the noise point if that is higher


def baseline_end(pulses, time_step, threshold = 0.1, baseline_samples = None):
    """
    How many samples at the start of each record (N, M) are baseline: `baseline_samples` if given (the
    config's, for records with a short pre-trigger), else the first 40 ns, ending at least 8 ns before
    the median threshold crossing so that no rising edge enters it (at least 10 samples).
    """
    cross = float(np.nanmedian(threshold_crossing(np.atleast_2d(pulses), threshold)))
    if baseline_samples is not None:
        if not 2 <= baseline_samples < cross:
            raise ValueError(f'baseline_samples = {baseline_samples}: the baseline needs at least 2 samples, all '
                             f'before the rising edge (the median pulse crosses {100 * threshold:g} % at sample '
                             f'{cross:.1f}).')
        return int(baseline_samples)
    end = min(int(round(40 / time_step)), int(cross) - int(round(8 / time_step)))
    if end < 10:
        raise ValueError(f'Only {max(end, 0)} pre-trigger samples before the rising edges (need >= 10, ending 8 ns '
                         'before the edge): set baseline_samples to the samples of baseline at the start of each '
                         'record, or record more baseline.')
    return end


def baseline_noise(pulses, time_step, threshold = 0.1, baseline_samples = None):
    """
    Baseline noise of max-normalised pulses (N, M): the median over pulses of the standard deviation
    of the baseline (baseline_end), as a fraction of the maximum.
    """
    x = np.asarray(pulses, dtype = np.float64)
    end = baseline_end(x, time_step, threshold, baseline_samples)
    return float(np.median(x[:, :end].std(axis = 1)))


def window_from_singles(pulses, time_step, threshold = 0.1, n_max = 20000, baseline_samples = None):
    """
    Crop and virtual-pair delays for one detector, from its max-normalised training pulses (N, M):

    - the pulse leaves the noise at NOISE_SIGMAS baseline sd (baseline_noise, on baseline_samples if given);
    - before: the median pulse keeps BASELINE_SAMPLES baseline samples before that point;
    - after: the median undelayed crop ends nearest CROP_END_LEVEL of the maximum;
    - max delay: the median time from the DELAY_LEVEL crossing (or the noise point, if higher) to the
      crop end, so the most-delayed copy still shows the edge up to the timing level. Measured on the
      edge in ns, not in samples, so it follows the pulse at any sampling step; at least one sample.
      Each pair member's delay is drawn up to it and rounded to whole samples (virtual_pairs).

    The crop stays aligned on the `threshold` crossing (anchor rule). Returns a dict with before,
    after (samples), max_delay_ns, and what they were measured from (noise_sd, noise_level,
    end_level: how far up the edge the undelayed crop ends, delay_level: the level the most-delayed
    copy still reaches).
    """
    x = np.asarray(pulses[:n_max], dtype = np.float64)
    cross = threshold_crossing(x, threshold)
    x, cross = x[np.isfinite(cross)], cross[np.isfinite(cross)]
    sd = baseline_noise(x, time_step, threshold, baseline_samples)
    noise_level = NOISE_SIGMAS * sd
    if noise_level >= threshold:
        raise ValueError(f'The baseline noise ({100 * sd:.2f} % of the maximum) is too high for a crop aligned at '
                         f'{100 * threshold:g} %: raise `threshold`, or set before_ns, after_ns and max_delay_ns.')
    noise_point = threshold_crossing(x, noise_level) - cross               # samples, relative to the crossing
    edge_sample = np.floor(cross) - cross
    before = int(round(float(np.nanmedian(edge_sample - noise_point)))) + BASELINE_SAMPLES

    levels = np.linspace(0.005, 0.8, 160)                                   # the median edge, level -> time
    times = np.maximum.accumulate(np.array([np.nanmedian(threshold_crossing(x, f) - cross) for f in levels]))
    frac = float(np.median(cross - np.floor(cross)))
    end = {a: a - 1 - frac for a in range(2, 64)}                           # crop end (samples after the crossing)
    level_at = lambda s: float(np.interp(s, times, levels))
    after = min(end, key = lambda a: abs(level_at(end[a]) - CROP_END_LEVEL))
    delay_level = max(DELAY_LEVEL, noise_level)
    level_point = float(np.nanmedian(threshold_crossing(x, delay_level) - cross))   # samples, relative to the crossing
    delay_samples = max(1.0, end[after] - level_point)
    if delay_samples == 1.0:
        warnings.warn(f'The edge is too fast for the sampling ({time_step:g} ns): the pair delays fall to their floor '
                      'of one sample, so the labels take only three values (-1, 0, +1 samples). Timing from such pairs '
                      'was worse on coarsely sampled data; consider a finer sampling, or set max_delay_ns.')
    return dict(before = before, after = after, max_delay_ns = round(delay_samples * time_step, 9),
                noise_sd = sd, noise_level = noise_level, end_level = level_at(end[after]), delay_level = delay_level)


def model_features(x, metadata):
    """What the model reads from crops or pairs x (N, F) or (N, F, 2), by its model type's `features`: x itself
    ('crop'), or its normalised moments ('moments', with the normalisation params stored in metadata)."""
    from .models import model_type
    if model_type(metadata['model_type']).features == 'crop':
        return x
    single = x.ndim == 2
    m = moments(x[:, :, None] if single else x, order = metadata['moments_order'])
    params = (np.array(metadata['normalization_params_min']), np.array(metadata['normalization_params_max']))
    m = apply_normalization(m, params, method = metadata['normalization_method'])
    return m[:, :, 0] if single else m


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
