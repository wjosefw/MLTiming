import numpy as np
import pytest

from mltiming.analysis import coincidence_resolution, fit_gaussian
from mltiming.traditional import cfd_time, leading_edge_time

from conftest import delay, make_pulses


def test_gaussian_fit_recovers_fwhm():
    x = np.random.default_rng(0).normal(0.0, 0.1, 200000)
    fit = fit_gaussian(x, nbins = 51, range = 0.5)
    assert fit.success and fit.fwhm == pytest.approx(2.35482 * 0.1, rel = 0.02)


def test_coincidence_resolution_finds_a_large_offset():
    tof = np.random.default_rng(1).normal(17.4, 0.12, 50000)
    offset, fit = coincidence_resolution(tof)
    assert offset == pytest.approx(17.4, abs = 0.01)
    assert fit.fwhm == pytest.approx(2.35482 * 0.12, rel = 0.03)


@pytest.mark.parametrize('sd', [0.03, 0.12, 0.8])
def test_coincidence_resolution_fit_range_follows_the_width(sd):
    rng = np.random.default_rng(2)
    tof = np.concatenate([rng.normal(-3.0, sd, 50000), rng.uniform(-9.0, 3.0, 2000)])   # peak on a flat background
    offset, fit = coincidence_resolution(tof)
    half = (fit.centers[-1] - fit.centers[0]) * 51 / 50 / 2
    assert half == pytest.approx(2.5 * 2.35482 * sd, rel = 0.05)
    assert offset == pytest.approx(-3.0, abs = sd / 10) and fit.fwhm == pytest.approx(2.35482 * sd, rel = 0.03)


def test_coincidence_resolution_rejects_a_spike():
    """A narrow spike on a wide distribution (times locked to the sampling grid): a fit to the spike is not a CTR."""
    rng = np.random.default_rng(3)
    tof = np.concatenate([rng.normal(0, 0.01, 6000), rng.uniform(-5, 5, 14000)])
    with pytest.raises(RuntimeError, match = 'not the peak'):
        coincidence_resolution(tof)


def test_coincidence_resolution_ignores_missing_times():
    tof = np.random.default_rng(4).normal(0.5, 0.1, 20000)
    with_nan = np.concatenate([tof, [np.nan] * 50])
    assert coincidence_resolution(with_nan)[1].fwhm == coincidence_resolution(tof)[1].fwhm


def test_leading_edge_time_in_ns():
    p = np.clip((np.arange(40) - 10) / 10, 0, 1)
    assert leading_edge_time(p, time_step = 0.2, threshold = 0.1) == pytest.approx(11 * 0.2)


def test_cfd_time_follows_a_whole_sample_shift():
    p = make_pulses(5, noise = 0.0)
    shifted = delay(p, 7)
    np.testing.assert_allclose(cfd_time(shifted, 0.2, 2.0, 0.2) - cfd_time(p, 0.2, 2.0, 0.2), 7 * 0.2, atol = 1e-9)


def test_cfd_time_is_nan_without_a_crossing():
    p = make_pulses(3, noise = 0.0)
    p[1] = np.linspace(1, 0, p.shape[1])             # falling only: no upward zero crossing after the minimum
    times = cfd_time(p, 0.2, 2.0, 0.2)
    assert np.isnan(times[1]) and np.isfinite(times[[0, 2]]).all()



def test_tof_on_the_sampling_grid_is_flagged():
    from mltiming.analysis import on_sampling_grid, suspicious_ctr
    rng = np.random.default_rng(0)
    lattice = 0.2 * rng.integers(-3, 4, 5000) + 0.013                  # every event at one phase of the 0.2 ns step
    real = rng.normal(0, 0.14, 5000)                                   # a 330 ps CTR: every phase
    assert on_sampling_grid(lattice, 0.2) and not on_sampling_grid(real, 0.2)
    assert not on_sampling_grid(rng.normal(0, 0.02, 5000), 0.2)       # 47 ps on 0.2 ns: still spread over phases
    assert 'sampling grid' in suspicious_ctr(lattice, 0.3, 0.2) and suspicious_ctr(real, 0.33, 0.2) is None
    assert 'below 0.1' in suspicious_ctr(real, 0.015, 0.2)
