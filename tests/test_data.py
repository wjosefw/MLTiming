import numpy as np
import pytest

from mltiming.data import check_pulses, detector_channels, open_events

from conftest import make_pulses


def test_open_events(tmp_path):
    np.save(tmp_path / 'one.npy', make_pulses(10))                  # one detector, (N, M)
    assert open_events(tmp_path / 'one.npy').shape == (10, 200, 1)
    np.savez(tmp_path / 'two.npz', data = np.zeros((4, 3, 2)))
    assert open_events(tmp_path / 'two.npz').shape == (4, 3, 2)
    np.savez(tmp_path / 'x.npz', pulses = np.zeros((2, 3)))
    with pytest.raises(ValueError, match = "no 'data' array"):
        open_events(tmp_path / 'x.npz')
    with pytest.raises(ValueError, match = 'expected'):
        np.save(tmp_path / 'flat.npy', np.zeros(5))
        open_events(tmp_path / 'flat.npy')


def test_detector_channels():
    assert detector_channels({'A': 0, 'B': 2}, 4) == {'A': 0, 'B': 2}
    with pytest.raises(ValueError, match = 'channel 2 does not exist'):
        detector_channels({'A': 0, 'B': 2}, 2)
    with pytest.raises(ValueError, match = 'one channel'):
        detector_channels({'A': [0, 1]})


def test_check_pulses():
    good = make_pulses(50)
    check_pulses(good)                                   # no warning
    with pytest.raises(ValueError, match = 'negative'):
        check_pulses(-good)
    with pytest.raises(ValueError, match = 'no pulses'):
        check_pulses(good[:0])
    with pytest.raises(ValueError, match = 'not look normalised'):
        check_pulses(500 * good)
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        check_pulses(bad)
    with pytest.raises(ValueError, match = r'expected pulses \(N, M\)'):
        check_pulses(np.stack([good, good], -1))
