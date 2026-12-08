import numpy as np
import pytest

from mltiming.data import check_pulses, load_array, load_detectors, select_channel

from conftest import make_pulses


def test_load_detectors_from_a_coincidence_file(coincidence_files):
    dets = load_detectors(coincidence_files['train'])
    assert [d.label for d in dets] == ['ch0', 'ch1'] and dets[0].pulses.shape == (300, 200)
    assert [d.label for d in load_detectors(coincidence_files['train'], channels = [1])] == ['ch1']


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


def test_select_channel():
    x = np.zeros((4, 5, 3))
    assert select_channel(x, 2).shape == (4, 5)
    assert select_channel(np.zeros((4, 5))).shape == (4, 5)
    with pytest.raises(ValueError):
        select_channel(x)
    with pytest.raises(ValueError):
        select_channel(x, 3)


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


def test_load_detectors_real_pairs(real_pair_files, tmp_path):
    dets = load_detectors(real_pair_files['train'], pairs = 'real')
    assert [d.label for d in dets] == ['ch0', 'ch2'] and dets[0].pulses.shape == (300, 200, 2)
    data = np.load(real_pair_files['train'])
    np.testing.assert_array_equal(dets[1].pulses, data[:, :, [2, 3]])
    swapped = load_detectors(real_pair_files['train'], channels = [1, 0], pairs = 'real')
    assert [d.label for d in swapped] == ['ch1'] and np.array_equal(swapped[0].pulses, data[:, :, [1, 0]])
    np.save(tmp_path / 'detA.npy', data[:, :, :2])                # one detector per file
    assert [d.label for d in load_detectors(str(tmp_path / 'detA.npy'), pairs = 'real')] == ['detA']
    with pytest.raises(ValueError, match = '2 channels per detector'):
        load_detectors(real_pair_files['train'], channels = [0, 1, 2], pairs = 'real')
    np.save(tmp_path / 'single.npy', data[:, :, 0])
    with pytest.raises(ValueError, match = '2 channels per detector'):
        load_detectors(str(tmp_path / 'single.npy'), pairs = 'real')
    # virtual pairs still see four detectors in the same file
    assert len(load_detectors(real_pair_files['train'])) == 4


def test_check_pulses_checks_each_record_of_a_real_pair():
    x = np.stack([make_pulses(50), 500 * make_pulses(50, seed = 1)], axis = -1)
    with pytest.raises(ValueError, match = 'record 1'):
        check_pulses(x)
