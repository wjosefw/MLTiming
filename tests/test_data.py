import numpy as np
import pytest

from mltiming.data import check_pulses, load_array, load_detectors

from conftest import make_pulses


def test_load_detectors_from_a_coincidence_file(coincidence_files):
    dets = load_detectors(coincidence_files['train'])
    assert [d.label for d in dets] == ['ch0', 'ch1'] and dets[0].pulses.shape == (300, 200)
    assert [d.label for d in load_detectors(coincidence_files['train'], channels = [1])] == ['ch1']
    with pytest.raises(ValueError, match = 'channel 2 does not exist'):
        load_detectors(coincidence_files['train'], channels = [2])


def test_load_detectors_from_one_file_per_detector(tmp_path):
    for name in ('detA', 'detB'):
        np.save(tmp_path / f'{name}.npy', make_pulses(10))
    dets = load_detectors([str(tmp_path / 'detA.npy'), str(tmp_path / 'detB.npy')])
    assert [d.label for d in dets] == ['detA', 'detB']


def test_load_detectors_rejects_duplicate_labels(tmp_path):
    np.save(tmp_path / 'a.npy', make_pulses(10))
    with pytest.raises(ValueError, match = 'share a label'):
        load_detectors([str(tmp_path / 'a.npy')] * 2)


def test_load_array_npz(tmp_path):
    np.savez(tmp_path / 'x.npz', data = np.zeros((2, 3)))
    assert load_array(str(tmp_path / 'x.npz')).shape == (2, 3)
    with pytest.raises(KeyError):
        load_array(str(tmp_path / 'x.npz'), key = 'pulses')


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
