"""Classical timing methods, for comparison: leading-edge (LED) and constant-fraction (CFD) discrimination."""
import numpy as np

from .preprocessing import threshold_crossing


def leading_edge_time(pulses, time_step, threshold = 0.1, anchor = 0.5):
    """
    Leading-edge time (ns from the first sample): where the pulse crosses `threshold` on its rising
    edge (threshold_crossing, anchor rule), linearly interpolated. NaN where there is no crossing.

    pulses: one pulse (M,) or pulses (N, M). Returns a float or (N,).
    """
    return time_step * threshold_crossing(pulses, threshold, anchor = anchor)


def cfd_time(pulses, fraction, delay, time_step):
    """
    Constant fraction discrimination of each pulse: the bipolar signal c(t) = y(t - delay) -
    fraction * y(t), the delayed copy linearly interpolated (delay in ns, any value), timed at the
    first upward zero crossing of c after its minimum (linearly interpolated). 0 for a pulse with no
    such crossing; the last sample time if the minimum is the last sample.

    pulses: (N, M) or one pulse (M,). Returns timestamps in ns from the first sample, (N,) or a float.
    """
    x = np.atleast_2d(np.asarray(pulses, dtype = np.float64))
    n, m = x.shape
    rows = np.arange(n)

    # Delayed copy: the fractional part of the delay by linear interpolation, then whole samples
    res = delay % time_step
    idel = int(delay / time_step)
    interp = x.copy()
    interp[:, 1:] = x[:, 1:] - (x[:, 1:] - x[:, :-1]) / time_step * res
    delayed = np.roll(interp, idel, axis = 1)
    delayed[:, :idel] = interp[:, :idel]
    c = delayed - fraction * x

    # First upward zero crossing after the minimum
    t = np.arange(m) * time_step
    imin = c.argmin(axis = 1)
    i = np.arange(m - 1)
    candidate = (i[None, :] >= imin[:, None]) & (((c[:, :-1] < 0) & (c[:, 1:] > 0)) | (c[:, :-1] == 0))
    found = candidate.any(axis = 1)
    k = candidate.argmax(axis = 1)
    c0, c1, t0, t1 = c[rows, k], c[rows, np.minimum(k + 1, m - 1)], t[k], t[np.minimum(k + 1, m - 1)]
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        slope = (c1 - c0) / (t1 - t0)
        crossing = -(c0 - slope * t0) / slope
    times = np.where(c0 == 0, t0, crossing)
    times = np.where(found, times, 0.0)
    times = np.where(imin == m - 1, t[-1], times)
    return times if np.ndim(pulses) == 2 else float(times[0])
