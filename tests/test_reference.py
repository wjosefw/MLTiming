"""mltiming.reference on synthetic coincidences of known CTR."""
import json

import numpy as np
import pytest

from mltiming import reference as R

M, TS, SIGMA = 200, 0.2, 0.1      # samples, ns, per-detector time jitter (ns): CTR = 2.35482 * sqrt(2) * SIGMA = 333 ps


def pulses(onset, rng):
    """Max-normalised pulses (rise ~2.4 ns, decay ~10 ns) starting at `onset` (samples), with noise."""
    t = np.arange(M)[None] - onset[:, None]
    p = np.where(t > 0, (1 - np.exp(-t / 5)) * np.exp(-t / 50), 0) + rng.normal(0, 0.002, (len(onset), M))
    return (p / p.max(1, keepdims=True)).astype(np.float32)


def dataset(tmp_path, detectors, n=3000, seed=0):
    """A prepared-dataset directory and its YAML; each timed channel jittered by SIGMA, copies are noise."""
    rng = np.random.default_rng(seed)
    t0 = 60 + rng.uniform(0, 20, n)
    chs = [c for ch in detectors.values() for c in (ch if isinstance(ch, list) else [ch])]
    timed = [ch[0] if isinstance(ch, list) else ch for ch in detectors.values()]
    x = np.stack([pulses(t0 + rng.normal(0, SIGMA / TS, n), rng) if c in timed else
                  rng.normal(0, 1, (n, M)).astype(np.float32) for c in chs], -1)
    out = tmp_path / 'out'
    out.mkdir()
    (a, ca), (b, cb) = detectors.items()                               # one pair, as prepare writes it
    ka = len(ca) if isinstance(ca, list) else 1
    np.savez(out / f'test_{a}_{b}.npz', data=x, time_step=TS)
    test = {f'{a} - {b}': dict(detectors=[a, b], file=f'test_{a}_{b}.npz', n=n, channels=chs, timed=[0, ka])}
    json.dump(dict(time_step=TS, detectors=detectors, test=test), open(out / 'info.json', 'w'))
    (tmp_path / 'dataset.yaml').write_text('out: out\n')
    return str(tmp_path / 'dataset.yaml'), out


def test_known_ctr(tmp_path):
    path, out = dataset(tmp_path, {'a': 0, 'b': 1})
    R.run_reference(path)
    r = json.load(open(out / 'reference.json'))['pairs']['a - b']
    for m in ('LED', 'CFD'):
        assert r[m]['ctr_held_out'] == pytest.approx(2.35482 * np.sqrt(2) * SIGMA * 1000, rel=0.1)
    assert r['LED']['setting']['level'] in R.LED_LEVELS
    assert (out / 'reference.png').exists()


def test_real_pairs_time_the_first_channel(tmp_path):
    """Detectors given as [timed, copy]: only the timed channels are used (the copies here are pure noise)."""
    path, out = dataset(tmp_path, {'A': [0, 1], 'B': [2, 3]})
    R.run_reference(path)
    res = json.load(open(out / 'reference.json'))
    assert res['pairs']['A - B']['LED']['ctr_held_out'] == pytest.approx(333, rel=0.1)


def test_a_spike_is_not_a_ctr():
    """A narrow spike on a wide distribution (TOFs of a setting that times in the noise, locked to the sampling grid):
    the fit locks onto the spike (36 ps), and ctr rejects it; a Gaussian peak passes."""
    rng = np.random.default_rng(1)
    tof = np.concatenate([rng.normal(0, 0.01, 6000), rng.uniform(-5, 5, 14000)])
    assert np.isnan(R.ctr(tof)[0])
    assert R.ctr(rng.normal(0, 0.1, 20000))[0] == pytest.approx(235.5, rel=0.05)
