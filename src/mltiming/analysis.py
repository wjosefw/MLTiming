"""Gaussian fits to time distributions and the coincidence time resolution (CTR)."""
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


def gauss(x, H, A, x0, sigma):
    """Gaussian on a constant background."""
    return H + A * np.exp(-(x - x0) ** 2 / (2 * sigma ** 2))


@dataclass(frozen = True)
class GaussianFit:
    """A gauss() fit to a histogram: its parameters (sigma in the units of the data), their standard
    errors (perr, in the order H, A, x0, sigma), the histogram fitted (bin centres and counts) and
    whether the fit worked (success; message says why not)."""
    H: float
    A: float
    x0: float
    sigma: float
    perr: np.ndarray
    centers: np.ndarray
    counts: np.ndarray
    success: bool
    message: str = 'OK'

    @property
    def fwhm(self):
        return 2.35482 * abs(self.sigma)

    @property
    def fwhm_err(self):
        return 2.35482 * self.perr[3]


def fit_histogram(centers, counts):
    """gauss() least-squares fitted to histogram counts at bin centres, started from their mean and
    standard deviation. Returns a GaussianFit; success is False (and the parameters NaN) if the
    histogram is empty or the fit does not converge."""
    centers, counts = np.asarray(centers, dtype = float), np.asarray(counts, dtype = float)
    nan4 = np.full(4, np.nan)
    if counts.sum() <= 0:
        return GaussianFit(*nan4, nan4, centers, counts, False, 'Empty histogram.')
    mean = np.sum(centers * counts) / np.sum(counts)
    sigma = np.sqrt(np.sum(counts * (centers - mean) ** 2) / np.sum(counts))
    try:
        popt, pcov = curve_fit(gauss, centers, counts, p0 = [counts.min(), counts.max(), mean, sigma])
    except (RuntimeError, ValueError) as e:
        return GaussianFit(*nan4, nan4, centers, counts, False, str(e))
    with np.errstate(invalid = 'ignore'):
        perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else nan4
    ok = bool(np.all(np.isfinite(popt)))
    return GaussianFit(*popt, perr, centers, counts, ok, 'OK' if ok else 'Non-finite parameters.')


def fit_gaussian(array, shift = 0.0, nbins = 51, range = 0.5, limit = 1):
    """Gaussian fit to the peak of the distribution of array - shift: the peak is located on a
    histogram over [-limit, limit], then a histogram of nbins over the peak +- range is fitted with
    fit_histogram. Returns a GaussianFit."""
    values = np.ravel(np.asarray(array, dtype = float) - shift)
    counts, edges = np.histogram(values, bins = nbins, range = [-limit, limit])
    centers = 0.5 * (edges[1:] + edges[:-1])
    peak = centers[np.argmax(counts)]
    counts, edges = np.histogram(values, bins = nbins, range = (peak - range, peak + range))
    return fit_histogram(0.5 * (edges[1:] + edges[:-1]), counts)


def get_gaussian_params(array, shift, nbins = 51, range = 0.5, limit = 1):
    """fit_gaussian as ((H, x0, FWHM), perr). Raises RuntimeError if the fit fails."""
    fit = fit_gaussian(array, shift, nbins = nbins, range = range, limit = limit)
    if not fit.success:
        raise RuntimeError(f'Gaussian fit failed: {fit.message}')
    return (fit.H, fit.x0, fit.fwhm), fit.perr


def calculate_gaussian_center(vector, nbins = 51, limit = 3):
    """Centroid (x0) of a gauss() fit to the histogram over [-limit, limit] of each row of vector
    (2-D). NaN, with a warning, for a row whose fit fails."""
    centroid = []
    for row in np.atleast_2d(vector):
        counts, edges = np.histogram(row, bins = nbins, range = [-limit, limit])
        fit = fit_histogram(0.5 * (edges[1:] + edges[:-1]), counts)
        if not fit.success:
            warnings.warn(f'Gaussian centroid fit failed: {fit.message}')
        centroid.append(fit.x0 if fit.success else np.nan)
    return np.array(centroid, dtype = 'float64')


def plot_gaussian(array, shift, nbins = 51, label = ' ', range = 0.8, limit = 1, color = None):
    """Histogram of array - shift around its peak (as fit_gaussian) with the Gaussian fit drawn over it
    (in color, or the next colour of the cycle)."""
    import matplotlib.pyplot as plt
    fit = fit_gaussian(array, shift, nbins = nbins, range = range, limit = limit)
    width = fit.centers[1] - fit.centers[0]
    lo, hi = fit.centers[0] - width / 2, fit.centers[-1] + width / 2
    values = np.ravel(np.asarray(array, dtype = float) - shift)
    _, _, patches = plt.hist(values, bins = nbins, range = (lo, hi), alpha = 0.5, label = label, color = color)
    if fit.success:
        x = np.linspace(lo, hi, 500)
        plt.plot(x, gauss(x, fit.H, fit.A, fit.x0, fit.sigma), color = patches[0].get_facecolor())
    else:
        warnings.warn(f'Gaussian fit failed: {fit.message}')
    plt.legend()
    return fit


RANGE_FWHM = 2.5   # coincidence_resolution fits the peak +- this many FWHM (+- 0.6 ns at the paper's 240 ps)
MIN_INSIDE = 0.5   # a fit is the CTR only if this share of the events is within +- FWHM of its peak (Gaussian: 98 %)
SUB_SAMPLE_CTR = 0.1   # a CTR below this fraction of the sampling step is flagged: times locked to the sampling grid
GRID_SHARE = 0.9       # TOF on the sampling grid: this share of the events within GRID_WIDTH samples of one phase
GRID_WIDTH = 0.05


def on_sampling_grid(tof, time_step):
    """True if the TOF values sit on the sampling grid (one phase of the time step, up to GRID_WIDTH samples, for
    GRID_SHARE of the events): the models give every event the same time relative to its edge sample, e.g. undertrained,
    so the CTR measures the sampling, not the timing. A real TOF spreads over every phase unless its jitter is far below
    a sample (then the CTR is below SUB_SAMPLE_CTR of the step, flagged too)."""
    tof = np.asarray(tof, np.float64)
    tof = tof[np.isfinite(tof)]
    if len(tof) == 0:
        return False
    phase = 2 * np.pi * (tof / time_step)
    centre = np.angle(np.mean(np.exp(1j * phase)))
    off = np.abs(np.angle(np.exp(1j * (phase - centre)))) / (2 * np.pi)          # samples from the mean phase
    return bool(np.mean(off < GRID_WIDTH) >= GRID_SHARE)


def suspicious_ctr(tof, fwhm, time_step):
    """Why a CTR (ns) of tof is not a timing resolution, or None: TOF on the sampling grid, or a CTR below
    SUB_SAMPLE_CTR of the time step."""
    if on_sampling_grid(tof, time_step):
        return ('the TOF values sit on the sampling grid (every event timed at the same point of its edge sample, e.g. '
                'an undertrained model): the CTR measures the sampling, not the timing')
    if fwhm < SUB_SAMPLE_CTR * time_step:
        return (f'a CTR below {SUB_SAMPLE_CTR:g} of the sampling step ({time_step:g} ns) usually means times locked to '
                'the sampling grid, not a real resolution')
    return None


def coincidence_resolution(tof, nbins = 51, range = None):
    """
    Coincidence time resolution of a TOF distribution (ns; non-finite entries, events without a timestamp,
    are ignored): centred on its median first (real
    detector pairs can be offset by far more than the CTR: cables, digitiser channels), then on the
    centroid of a Gaussian fit over median +- 6 ns (or the median of those events if that fit fails),
    then fitted over that centroid +- range.
    range None (default): RANGE_FWHM times the width of the distribution, so the fit covers the same
    part of the peak whatever the CTR; the width is the FWHM of a first fit over RANGE_FWHM times a
    robust FWHM (from the median absolute deviation). A number: that range (ns).

    The fit must be the peak of the distribution: under MIN_INSIDE of the events within +- FWHM of it (a Gaussian
    holds 98 %, measured peaks 97-98 %) means it locked onto a spike. Times locked to the sampling grid (an
    untrained model, a CFD timing in the baseline noise) give TOFs on a lattice of whole samples, and a fit to its
    central spike reads as a CTR of a few tens of ps.

    Returns (offset, fit): the peak of the distribution (ns) and the GaussianFit of tof - centroid
    (fit.fwhm is the CTR in ns). Raises RuntimeError if the fit fails or is not the peak.
    """
    tof = np.asarray(tof, dtype = float)
    tof = tof[np.isfinite(tof)]                  # events without a timestamp (NaN) have no TOF
    if len(tof) == 0:
        raise RuntimeError('No finite time differences to fit.')
    median = np.median(tof)
    counts, edges = np.histogram(tof - median, bins = nbins, range = [-6, 6])
    coarse = fit_histogram(0.5 * (edges[1:] + edges[:-1]), counts)
    near = tof[np.abs(tof - median) < 6]
    # a peak narrower than one of those bins (~0.24 ns) can defeat that fit: then the median of the events near it
    centroid = median + coarse.x0 if coarse.success and abs(coarse.x0) < 6 else np.median(near)
    if range is None:
        near = tof[np.abs(tof - centroid) < 6] - centroid
        width = 2.35482 * 1.4826 * np.median(np.abs(near - np.median(near)))
        first = fit_gaussian(tof, centroid, nbins = nbins, range = RANGE_FWHM * width, limit = max(1, RANGE_FWHM * width))
        width = first.fwhm if first.success else width
        range = RANGE_FWHM * width
    fit = fit_gaussian(tof, centroid, nbins = nbins, range = range, limit = max(1, range))
    if not fit.success:
        raise RuntimeError(f'Gaussian fit failed: {fit.message}')
    inside = np.mean(np.abs(tof - centroid - fit.x0) < fit.fwhm)
    if inside < MIN_INSIDE:
        raise RuntimeError(f'The Gaussian fit ({1000 * fit.fwhm:.1f} ps FWHM) is not the peak of the distribution: only '
                           f'{100 * inside:.0f} % of the events are within +- FWHM of it (a Gaussian peak: 98 %). The '
                           'times are likely locked to the sampling grid (e.g. an untrained model).')
    return centroid + fit.x0, fit


def plot_coincidence(tof, nbins = 51, range = None, label = None, color = None):
    """Histogram of tof - offset with its Gaussian fit (coincidence_resolution, same range), labelled with
    the CTR. Returns (offset, fit) as coincidence_resolution."""
    offset, fit = coincidence_resolution(tof, nbins = nbins, range = range)
    text = f'CTR {1000 * fit.fwhm:.1f} ps' if label is None else f'{label}: CTR {1000 * fit.fwhm:.1f} ps'
    half = (fit.centers[-1] - fit.centers[0]) * nbins / (nbins - 1) / 2     # the range of that fit
    plot_gaussian(tof, offset - fit.x0, nbins = nbins, range = half, limit = max(1, half), label = text, color = color)
    return offset, fit
