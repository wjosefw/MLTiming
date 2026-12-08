import numpy as np
import pytest

from mltiming.preprocessing import (apply_normalization, baseline_end, baseline_noise, copy_delay, crop_pulses,
                                    make_pairs, moments, normalize, normalize_by_max, threshold_crossing,
                                    window_from_singles)

from conftest import make_copies, make_pulses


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
    """A pulse paired with itself (virtual pairs)."""
    np.random.seed(0)
    _, edge = crop_pulses(pulses, 0.1, 8, 5)
    pairs, labels = make_pairs(pulses, pulses, edge, 8, 5, time_step = 0.2, max_delay = 1.0)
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


@pytest.mark.parametrize('delay_ns', [1.13, -0.87, 1.0])
def test_copy_delay_is_measured(delay_ns):
    x = make_copies(400, delay_ns = delay_ns)
    assert copy_delay(x[:, :, 0], x[:, :, 1], 0.2) == pytest.approx(delay_ns, abs = 0.01)


@pytest.mark.parametrize('delay_ns', [1.13, -0.87])
def test_real_pair_labels_are_the_time_difference_of_the_members(delay_ns):
    """Linear-ramp pulses (interpolated crossings exact at any sampling phase), the copy at a delay that is not
    a whole number of samples: the label equals the difference of the members' crossing times in crop time,
    so it is exact, not rounded to the sampling grid."""
    rng = np.random.default_rng(0)
    t = np.arange(200) * 0.2
    t0 = rng.uniform(20, 30, 300)
    x = [np.clip((t[None, :] - t0[:, None] - d) / 2.0, 0, 1) for d in (0.0, delay_ns)]
    np.random.seed(0)
    before, after = 4, 12
    _, edges = crop_pulses(x[0], 0.1, before, after)
    pairs, labels = make_pairs(x[0], x[1], edges, before, after, 0.2, max_delay = 1.0, delay_ns = delay_ns)
    assert pairs.shape == (300, 16, 2) and labels.shape == (300,)
    times = [0.2 * threshold_crossing(pairs[:, :, k], 0.1) for k in (0, 1)]
    np.testing.assert_allclose(times[0] - times[1], labels, atol = 1e-4)
    assert len(np.unique(np.round(labels, 4))) > 5            # the random whole-sample delays are there


def test_real_pairs_with_the_copy_delay_alone_match_the_timed_crop():
    """A copy delayed by whole samples and no random delays: both members are the same crop, label 0."""
    np.random.seed(0)
    x = make_copies(50, delay_ns = 0.6, noise = 0.0)             # 3 samples
    _, edges = crop_pulses(x[:, :, 0], 0.1, 8, 5)
    pairs, labels = make_pairs(x[:, :, 0], x[:, :, 1], edges, 8, 5, 0.2, max_delay = 0.0, delay_ns = 0.6)
    np.testing.assert_allclose(pairs[:, :, 0], pairs[:, :, 1], atol = 1e-5)
    np.testing.assert_allclose(labels, 0, atol = 1e-6)


def test_window_warns_when_the_delays_hit_their_floor():
    """An edge of about one sample: the pair delays cannot shrink below one sample."""
    fast = make_pulses(500, rise = 0.05)
    with pytest.warns(UserWarning, match = 'floor'):
        window = window_from_singles(fast, 0.2)
    assert window['max_delay_ns'] == pytest.approx(0.2)



def test_short_pre_trigger_needs_baseline_samples():
    """Edges ~6 ns into the record: too little baseline for the automatic rule, which says to set baseline_samples;
    with it, the noise is measured on those samples and the window rules work."""
    short = make_pulses(2000, start = np.random.default_rng(1).uniform(5, 6, 2000))
    with pytest.raises(ValueError, match = 'set baseline_samples'):
        window_from_singles(short, 0.2)
    assert baseline_end(short, 0.2, baseline_samples = 20) == 20
    long_sd = baseline_noise(make_pulses(2000), 0.2)                       # the same noise, 20-30 ns of baseline
    assert baseline_noise(short, 0.2, baseline_samples = 20) == pytest.approx(long_sd, rel = 0.1)
    w = window_from_singles(short, 0.2, baseline_samples = 20)
    assert w['before'] > 0 and w['after'] > 0
    with pytest.raises(ValueError, match = 'before the rising edge'):
        baseline_end(short, 0.2, baseline_samples = 40)                    # reaches into the edge
