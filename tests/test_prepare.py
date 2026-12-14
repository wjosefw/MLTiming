"""mltiming.prepare on synthetic coincidence data."""
import json

import numpy as np
import pytest

from mltiming import prepare as P

M, ONSET = 300, 80
TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def pulses(amp, rng, delay=0):
    """Pulses of amplitude amp (n,), rise ~1 ns and decay ~10 ns at 0.2 ns, onset jittered, plus noise."""
    t = np.arange(M)[None] - (ONSET + delay + rng.uniform(0, 1, len(amp)))[:, None]
    shape = np.where(t > 0, (1 - np.exp(-t / 5)) * np.exp(-t / 50), 0)
    return (amp[:, None] * shape / 0.82 + rng.normal(0, 0.002, (len(amp), M))).astype(np.float32)


def spectrum(n, rng):
    """Photopeak at 1 (2 % sigma) for 60 % of the events, a flat continuum 0.1 - 0.7 for the rest."""
    peak = rng.random(n) < 0.6
    return np.where(peak, rng.normal(1.0, 0.02, n), rng.uniform(0.1, 0.7, n))


@pytest.fixture
def coincidences(tmp_path):
    """(N, M, 2) events of two detectors, positive and baseline-subtracted."""
    rng = np.random.default_rng(0)
    n = 6000
    x = np.stack([pulses(spectrum(n, rng), rng), pulses(spectrum(n, rng), rng)], -1)
    path = tmp_path / 'run.npy'
    np.save(path, x)
    return path, x


def write_yaml(tmp_path, **keys):
    keys.setdefault('pairs', 'virtual')
    path = tmp_path / 'dataset.yaml'
    path.write_text('\n'.join(f'{k}: {json.dumps(v)}' for k, v in keys.items()) + '\n')
    return str(path)


def test_energy_is_the_trapezoid_over_the_record():
    rng = np.random.default_rng(1)
    x = pulses(np.array([1.0, 0.5]), rng)[:, :, None]
    e = P.energies(x)[:, 0]
    for k in range(2):
        assert e[k] == pytest.approx(TRAPZ(x[k, :, 0].astype(np.float64)), rel=1e-6)


def test_measured_gate_is_on_the_photopeak():
    rng = np.random.default_rng(2)
    amp = spectrum(20000, rng)
    e = P.energies(pulses(amp, rng)[:, :, None])[:, 0]
    ratio = np.median(e[np.abs(amp - 1) < 0.005])                    # area of a unit pulse
    gate, peak = P.measured_gate(e)
    assert peak['mean'] == pytest.approx(ratio, rel=0.005)
    assert peak['sigma'] / peak['mean'] == pytest.approx(0.02, rel=0.15)
    assert gate[1] - gate[0] == pytest.approx(2.35482 * peak['sigma'], rel=1e-9)


def test_prepare_two_detectors(coincidences, tmp_path):
    path, x = coincidences
    cfg, ev = P.load_dataset(write_yaml(tmp_path, data=str(path), out=str(tmp_path / 'out'), time_step=0.2,
                                       detectors={'ch0': 0, 'ch1': 1},
                                       n_train=500, n_val=100))
    info = P.prepare(cfg, ev, figure=False)
    out = tmp_path / 'out'
    test, tr, va = (np.load(out / f)['data'] for f in ('test_ch0_ch1.npz', 'ch0_train.npz', 'ch0_val.npz'))
    t = info['test']['ch0 - ch1']
    assert test.shape[1:] == (M, 2) and tr.shape == (500, M) and va.shape == (100, M)
    assert 0.17 < t['coincidences'] / len(x) < 0.25                                # (0.6 x 0.76)^2 in both gates
    assert t['n'] == len(test) and len(test) + t['dropped_no_crossing'] == t['coincidences'] - 600   # the rest
    assert np.allclose(np.median(test.max(1)), 1, atol=0.05) and (test[:, :, 1].max(1) > 0.5).all()
    seen = {r.tobytes() for r in test[:, :, 0]}                                     # singles never in the test set
    assert not any(r.tobytes() in seen for r in np.concatenate([tr, va]))
    assert set(json.load(open(out / 'info.json'))) >= {'gate', 'photopeak', 'test', 'ch0', 'ch1'}


def test_real_pairs_layout(tmp_path):
    rng = np.random.default_rng(3)
    n = 5000
    a, b = spectrum(n, rng), spectrum(n, rng)
    s = rng.integers(0, 10**6)
    x = np.stack([pulses(a, np.random.default_rng(s)), pulses(a, np.random.default_rng(s), delay=5),
                  pulses(b, rng), pulses(b, rng, delay=5)], -1)
    np.save(tmp_path / 'run.npy', x)
    cfg, ev = P.load_dataset(write_yaml(tmp_path, data='run.npy', out='out', time_step=0.2,
                                       detectors={'A': [0, 1], 'B': [2, 3]}, n_train=500, n_val=100))
    info = P.prepare(cfg, ev, figure=False)
    assert np.load(tmp_path / 'out' / 'A_train.npz')['data'].shape == (500, M, 2)
    t = info['test']['A - B']
    assert np.load(tmp_path / 'out' / 'test_A_B.npz')['data'].shape[1:] == (M, 2) and t['channels'] == [0, 2]


def test_detectors_say_what_the_channels_are(tmp_path):
    """`detectors` is required and alone says what the channels are; pairs only how training uses them."""
    x = np.zeros((10, M, 4), np.float32)
    np.save(tmp_path / 'four.npy', x)
    base = dict(data='four.npy', out='out', time_step=0.2)
    det = lambda **k: P.load_dataset(write_yaml(tmp_path, **base, **k))[0]['detectors']
    with pytest.raises(ValueError, match='`detectors` is required'):
        det()
    both = {'A': [0, 1], 'B': [2, 3]}
    assert det(detectors=both) == det(detectors=both, pairs='real', copy_delay_ns=1.0) == both
    assert det(detectors={'A': [1, 0]}, pairs='real', copy_delay_ns=1.0) == {'A': [1, 0]}
    with pytest.raises(ValueError, match='recorded copy'):
        det(pairs='real', copy_delay_ns=1.0, detectors={'A': 0, 'B': 2})
    with pytest.raises(ValueError, match='all single channels, or all'):
        det(detectors={'A': 0, 'B': [2, 3]})
    with pytest.raises(ValueError, match='`gate` names ch1, not detectors'):
        det(detectors={'ch0': [0, 1]}, gate={'ch0': [0, 1], 'ch1': [0, 1]})
    with pytest.raises(ValueError, match='`photopeak_search` names B'):
        det(detectors={'A': 0}, photopeak_search={'B': [0, 1]})


def test_only_positive_baseline_subtracted_pulses(coincidences, tmp_path):
    """Negative pulses, or records with an offset (raw ADC counts), are refused with what to do."""
    _, x = coincidences
    for name, bad, match in (('neg', x * np.array([1, -1], np.float32), 'channel 1: the pulses look negative'),
                             ('adc', (14000 - 3000 * x).astype(np.uint16), 'channel 0: the records do not start near zero')):
        np.save(tmp_path / f'{name}.npy', bad)
        cfg, ev = P.load_dataset(write_yaml(tmp_path, data=f'{name}.npy', out='out', time_step=0.2, detectors={'ch0': 0, 'ch1': 1}))
        with pytest.raises(ValueError, match=match):
            P.prepare(cfg, ev, figure=False)


def test_only_numpy_events(coincidences, tmp_path):
    _, x = coincidences
    np.ascontiguousarray(x, np.float32).tofile(tmp_path / 'events.dat')
    with pytest.raises(ValueError, match='NumPy'):
        P.load_dataset(write_yaml(tmp_path, data='events.dat', out='out', time_step=0.2, detectors={'ch0': 0, 'ch1': 1}))
    np.savez(tmp_path / 'events.npz', data=x)
    cfg, ev = P.load_dataset(write_yaml(tmp_path, data='events.npz', out='out', time_step=0.2, detectors={'ch0': 0, 'ch1': 1}))
    assert ev.shape == x.shape and cfg['detectors'] == {'ch0': 0, 'ch1': 1}


def test_config_errors(coincidences, tmp_path):
    path, _ = coincidences
    with pytest.raises(ValueError, match='time_step'):
        P.load_dataset(write_yaml(tmp_path, data=str(path), out='out', detectors={'ch0': 0, 'ch1': 1}))
    with pytest.raises(ValueError, match='unknown config key'):
        P.load_dataset(write_yaml(tmp_path, data=str(path), out='out', time_step=0.2, detectors={'ch0': 0, 'ch1': 1}, gates={}))
    with pytest.raises(ValueError, match='channel 5'):
        P.load_dataset(write_yaml(tmp_path, data=str(path), out='out', time_step=0.2, detectors={'a': 5}))


def test_splits_are_the_first_coincidences(coincidences, tmp_path):
    """Training and validation singles are the first n_train, then n_val coincidences; too few for a test set is an
    error."""
    path, x = coincidences
    cfg, ev = P.load_dataset(write_yaml(tmp_path, data=str(path), out=str(tmp_path / 'out'), time_step=0.2,
                                       detectors={'ch0': 0, 'ch1': 1},
                                       n_train=300, n_val=100))
    info = P.prepare(cfg, ev, figure=False)
    e = P.energies(x)
    g = info['gate']
    both = np.flatnonzero(np.all([(e[:, c] > g[d][0]) & (e[:, c] < g[d][1]) for c, d in enumerate(('ch0', 'ch1'))], 0))
    norm = P.normalize_by_max(x[both[:400], :, 0])
    tr, va = np.load(tmp_path / 'out' / 'ch0_train.npz')['data'], np.load(tmp_path / 'out' / 'ch0_val.npz')['data']
    assert np.array_equal(tr, norm[:300]) and np.array_equal(va, norm[300:])
    cfg, ev = P.load_dataset(write_yaml(tmp_path, data=str(path), out=str(tmp_path / 'out'), time_step=0.2,
                                       detectors={'ch0': 0, 'ch1': 1},
                                       n_train=100000, n_val=1))
    with pytest.raises(ValueError, match='lower n_train and n_val'):
        P.prepare(cfg, ev, figure=False)


def test_next_steps_of_one_detector(coincidences, tmp_path):
    path, _ = coincidences
    cfg, ev = P.load_dataset(write_yaml(tmp_path, data=str(path), out='out', time_step=0.2, detectors={'A': 0},
                                       n_train=500, n_val=100))
    info = P.prepare(cfg, ev, figure=False)
    steps = P.next_steps(cfg, info)
    assert not any(line.startswith('mltiming run') for line in steps.splitlines()) and 'mltiming train' in steps


def test_test_coincidences_per_detector_pair(tmp_path):
    """Three detectors: each pair's test set holds the events with both in their gates, whatever the third does, that
    neither trained on; a detector's training singles are in none of its pairs' test sets."""
    rng = np.random.default_rng(5)
    n = 6000
    x = np.stack([pulses(spectrum(n, rng), rng) for _ in range(3)], -1)
    np.save(tmp_path / 'three.npy', x)
    cfg, ev = P.load_dataset(write_yaml(tmp_path, data='three.npy', out='out', time_step=0.2,
                                       detectors={'ch0': 0, 'ch1': 1, 'ch2': 2}, n_train=500, n_val=100))
    info = P.prepare(cfg, ev, figure=False)
    assert list(info['test']) == ['ch0 - ch1', 'ch0 - ch2', 'ch1 - ch2']
    for pair, t in info['test'].items():
        test = np.load(tmp_path / 'out' / t['file'])['data']
        assert test.shape[1:] == (M, 2) and len(test) == t['n']
        assert 0.17 < t['coincidences'] / n < 0.25                  # two gates, not three: (0.6 x 0.76)^2
    train = np.load(tmp_path / 'out' / 'ch2_train.npz')['data']
    for f in ('test_ch0_ch2.npz', 'test_ch1_ch2.npz'):
        seen = {r.tobytes() for r in np.load(tmp_path / 'out' / f)['data'][:, :, 1]}
        assert not any(r.tobytes() in seen for r in train)
