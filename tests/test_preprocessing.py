import numpy as np
import pytest

from mltiming.preprocessing import (apply_normalization, baseline_noise, crop_pulses, moments,
                                    normalize, normalize_by_max, threshold_crossing, virtual_pairs,
                                    window_from_singles)


def ramp(m = 40, start = 10, length = 10):
    """0 up to sample `start`, then a linear rise to 1 over `length` samples, then 1."""
    return np.clip((np.arange(m) - start) / length, 0, 1)


def test_threshold_crossing_interpolates_on_a_ramp():
    assert threshold_crossing(ramp(), 0.1) == pytest.approx(11.0)
    assert threshold_crossing(ramp(), 0.25) == pytest.approx(12.5)
    batch = np.stack([ramp(start = 10), ramp(start = 13)])
    np.testing.assert_allclose(threshold_crossing(batch, 0.1), [11.0, 14.0])


def test_threshold_crossing_ignores_noise_below_the_anchor():
    p = ramp(start = 20)
    p[5] = 0.3          # a spike above the threshold but below half the maximum
    assert threshold_crossing(p, 0.1) == pytest.approx(21.0)


def test_threshold_crossing_nan_without_rising_edge():
    assert np.isnan(threshold_crossing(np.full(30, 0.5), 0.1))


def test_crop_puts_the_edge_sample_at_index_before(pulses):
    crops, edge = crop_pulses(pulses, threshold = 0.1, before = 8, after = 5)
    assert crops.shape == (len(pulses), 13) and crops.dtype == np.float32
    assert np.all(crops[:, 8] <= 0.1) and np.all(crops[:, 9] > 0.1)
    np.testing.assert_array_equal(crops[:, 8], pulses[np.arange(len(pulses)), edge])


def test_crop_rejects_pulses_without_crossing():
    with pytest.raises(ValueError, match = 'never cross'):
        crop_pulses(-np.stack([ramp(), ramp()]), threshold = 0.1)


def test_virtual_pairs_are_delayed_copies(pulses):
    np.random.seed(0)
    _, edge = crop_pulses(pulses, 0.1, 8, 5)
    pairs, labels = virtual_pairs(pulses, edge, 8, 5, time_step = 0.2, max_delay = 1.0)
    assert pairs.shape == (len(pulses), 13, 2)
    shifts = labels / 0.2
    np.testing.assert_allclose(shifts, np.round(shifts), atol = 1e-5)      # whole samples
    assert np.abs(labels).max() <= 1.0 + 1e-6
    # A pair with label 0 holds two identical copies; with label k samples > 0, member 0 is member 1 delayed by k
    same = labels == 0
    np.testing.assert_array_equal(pairs[same, :, 0], pairs[same, :, 1])
    i = np.flatnonzero(labels > 0)[0]
    k = int(round(shifts[i]))
    np.testing.assert_array_equal(pairs[i, k:, 0], pairs[i, :-k, 1])


def test_window_from_singles_follows_the_rules():
    from conftest import make_pulses
    from mltiming.preprocessing import BASELINE_SAMPLES, CROP_END_LEVEL, DELAY_LEVEL, threshold_crossing
    x = make_pulses(2000, rise = 2.0, onset = 3, noise = 0.003)
    noisy = make_pulses(2000, rise = 2.0, onset = 3, noise = 0.01)
    assert baseline_noise(noisy, 0.2) / baseline_noise(x, 0.2) == pytest.approx(10 / 3, rel = 0.05)
    w = window_from_singles(x, 0.2)
    assert abs(w['end_level'] - CROP_END_LEVEL) < 0.1
    # The median pulse keeps ~BASELINE_SAMPLES samples between the crop start and its noise point
    cross = threshold_crossing(x, 0.1)
    start = np.floor(cross) - w['before']
    kept = np.median(threshold_crossing(x, w['noise_level']) - start)
    assert abs(kept - BASELINE_SAMPLES) <= 1
    # The most-delayed copy still shows the edge up to DELAY_LEVEL: its crop ends at the median DELAY_LEVEL crossing
    end = np.floor(cross) + w['after'] - 1
    assert w['delay_level'] == DELAY_LEVEL
    assert np.median(end - w['max_delay_ns'] / 0.2 - threshold_crossing(x, DELAY_LEVEL)) == pytest.approx(0, abs = 0.5)
    # The delay follows the pulse, not the sample count: the same pulses decimated to 0.4 ns keep it within a sample
    w2 = window_from_singles(x[:, ::2], 0.4)
    assert abs(w2['max_delay_ns'] - w['max_delay_ns']) < 0.4
    # Noisier pulses: the noise point moves up the edge, so fewer samples before the crossing
    assert window_from_singles(noisy, 0.2)['before'] < w['before']


def test_window_from_singles_refuses_noise_above_the_alignment():
    from conftest import make_pulses
    with pytest.raises(ValueError, match = 'too high'):
        window_from_singles(make_pulses(500, noise = 0.05), 0.2)


def test_normalize_round_trip_and_channel_zero_stats():
    rng = np.random.default_rng(0)
    x = rng.normal(size = (50, 3, 2))
    for method in ('min-max', 'standardization'):
        y, params = normalize(x, method)
        np.testing.assert_allclose(apply_normalization(x, params, method), y)
        ref = (x[:, :, 0] - x[:, :, 0].min(0)) / np.ptp(x[:, :, 0], 0) if method == 'min-max' else \
              (x[:, :, 0] - x[:, :, 0].mean(0)) / x[:, :, 0].std(0)
        np.testing.assert_allclose(y[:, :, 0], ref)
    with pytest.raises(ValueError):
        normalize(x, 'max')


def test_moments_shape():
    assert moments(np.ones((4, 13, 2)), order = 3).shape == (4, 3, 2)


def test_normalize_by_max_finds_the_peak_between_samples():
    t = np.arange(40, dtype = float)
    pulse = 2.0 - 0.01 * (t - 20.4) ** 2           # a parabola peaking at 2.0 between samples
    out = normalize_by_max(pulse[None, :])
    assert out.max() == pytest.approx(1.0, abs = 1e-3) and out.max() < 1.0
    assert normalize_by_max(np.stack([pulse, pulse], -1)[None]).shape == (1, 40, 2)
