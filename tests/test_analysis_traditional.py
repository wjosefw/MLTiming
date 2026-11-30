import numpy as np
import pytest

from mltiming.analysis import coincidence_resolution, ctr_subsets, fit_gaussian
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
    assert ctr_subsets(tof, subsets = 5).shape == (5,)


def test_leading_edge_time_in_ns():
    p = np.clip((np.arange(40) - 10) / 10, 0, 1)
    assert leading_edge_time(p, time_step = 0.2, threshold = 0.1) == pytest.approx(11 * 0.2)


def test_cfd_time_follows_a_whole_sample_shift():
    p = make_pulses(5, noise = 0.0)
    shifted = delay(p, 7)
    np.testing.assert_allclose(cfd_time(shifted, 0.2, 2.0, 0.2) - cfd_time(p, 0.2, 2.0, 0.2), 7 * 0.2, atol = 1e-9)
