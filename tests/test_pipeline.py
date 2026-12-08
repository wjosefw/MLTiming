"""mltiming.pipeline end to end on synthetic coincidences, CPU, a few epochs."""
import json
import os

import numpy as np
import pytest

from mltiming import pipeline as RUN
from test_prepare import spectrum, write_yaml
from test_reference import SIGMA, TS, pulses


@pytest.fixture
def dataset(tmp_path):
    """Two detectors, photopeak spectra, a common onset and SIGMA of jitter each: CTR 333 ps."""
    rng = np.random.default_rng(0)
    n = 4000
    t0 = 60 + rng.uniform(0, 20, n)
    x = np.stack([spectrum(n, rng)[:, None] * pulses(t0 + rng.normal(0, SIGMA / TS, n), rng) for _ in range(2)], -1)
    np.save(tmp_path / 'run.npy', x.astype(np.float32))
    return tmp_path


def test_one_model_type_then_another(dataset):
    path = write_yaml(dataset, data='run.npy', out='out', time_step=0.2, n_train=600, n_val=150,
                      models=['CNN'], train={'epochs': 2})
    res = RUN.run(path, device='cpu')['ch0 - ch1']
    assert [r['method'] for r in res['methods']] == ['LED', 'CFD', 'CNN, virtual pairs']
    for d in ('ch0', 'ch1'):                              # each detector's own model settings
        meta = json.load(open(dataset / 'out' / 'models' / f'CNN_virtual_{d}.json'))
        assert f"{d}: 2 epochs, window {meta['before_samples']} + {meta['after_samples']} samples" in res['methods'][2]['setting']
    assert res['methods'][0]['ctr_held_out'] == pytest.approx(333, rel=0.15)      # LED
    assert res['methods'][1]['ctr_held_out'] == pytest.approx(333, rel=0.15)      # CFD
    out = dataset / 'out'
    assert {'results.md', 'results.json', 'reference.json', 'run.json', 'test_ch0_ch1.npz'} <= set(os.listdir(out))
    ckpt = out / 'models' / 'CNN_virtual_ch0.pt'
    stamp = ckpt.stat().st_mtime_ns

    # one more model type and a registered pair generator: only the new models are trained
    from mltiming.pairs import PAIRS, VirtualPairs, register_pairs

    @register_pairs
    class Redrawn(VirtualPairs):
        name = 'redrawn'
        redraw = True

    try:
        path = write_yaml(dataset, data='run.npy', out='out', time_step=0.2, n_train=600, n_val=150,
                          models=['CNN', 'MLP'], pairs=['virtual', 'redrawn'], train={'epochs': 2})
        res = RUN.run(path, device='cpu')['ch0 - ch1']
    finally:
        PAIRS.pop('redrawn')
    assert [r['method'] for r in res['methods']][2:] == ['CNN, virtual pairs', 'CNN, redrawn pairs',
                                                         'MLP, virtual pairs', 'MLP, redrawn pairs']
    assert ckpt.stat().st_mtime_ns == stamp
    assert len(json.load(open(out / 'run.json'))['models']) == 8

    # a dataset setting changed: everything is redone
    path = write_yaml(dataset, data='run.npy', out='out', time_step=0.2, n_train=500, n_val=150,
                      models=['CNN'], train={'epochs': 2})
    RUN.run(path, device='cpu')
    assert ckpt.stat().st_mtime_ns != stamp
    assert list(json.load(open(out / 'run.json'))['models']) == ['CNN_virtual_ch0', 'CNN_virtual_ch1']


def test_run_config_errors(dataset):
    """Every setting is checked before any step runs."""
    base = dict(data='run.npy', out='out', time_step=0.2)
    for extra, match in [(dict(models=['RNN']), 'model_type must be one of'), (dict(pairs=['splice']), 'pairs must be one of'),
                         (dict(train={'time_step': 0.1}), 'time step'), (dict(train={'threshold': 0.2}), 'threshold'),
                         (dict(train={'epochz': 1}), 'unknown config key'), (dict(train={'epochs': 'many'}), 'epochs must be'),
                         (dict(time_step='0.2ns'), 'time_step must be a number'), (dict(detectors=[0, 1]), 'detectors must be'),
                         (dict(pairs=['real']), r'\[timed, copy\]'), (dict(detectors={'A': 0}), 'one detector'),
                         (dict(plugins=['missing.py']), 'no file'), (dict(n_train=0), 'n_train must be greater than 0')]:
        with pytest.raises((ValueError, FileNotFoundError), match=match):
            RUN.run_config(write_yaml(dataset, **{**base, **extra}))
    with pytest.raises(ValueError, match='copy_delay_ns'):
        RUN.run_config(write_yaml(dataset, **base, detectors={'A': [0, 1], 'B': [1, 0]}, pairs=['real']))
    assert not (dataset / 'out').exists()


def test_run_warns_about_settings_no_listed_model_reads(dataset):
    base = dict(data='run.npy', out='out', time_step=0.2)
    with pytest.warns(UserWarning, match='kan_architecture'):
        RUN.run_config(write_yaml(dataset, **base, models=['CNN', 'MLP'], train={'num_neurons': 8, 'kan_architecture': [3, 2, 1]}))


def test_every_detector_pair(tmp_path):
    """Three detectors: one model each, every pair timed on its own test coincidences."""
    rng = np.random.default_rng(1)
    n = 4000
    t0 = 60 + rng.uniform(0, 20, n)
    x = np.stack([spectrum(n, rng)[:, None] * pulses(t0 + rng.normal(0, SIGMA / TS, n), rng) for _ in range(3)], -1)
    np.save(tmp_path / 'three.npy', x.astype(np.float32))
    path = write_yaml(tmp_path, data='three.npy', out='out', time_step=0.2, n_train=400, n_val=100,
                      models=['CNN'], train={'epochs': 2})
    res = RUN.run(path, device='cpu')
    assert list(res) == ['ch0 - ch1', 'ch0 - ch2', 'ch1 - ch2']
    info = json.load(open(tmp_path / 'out' / 'info.json'))
    for pair, r in res.items():
        assert [m['method'] for m in r['methods']] == ['LED', 'CFD', 'CNN, virtual pairs']
        assert r['coincidences'] == info['test'][pair]['n']
        assert r['methods'][0]['ctr_held_out'] == pytest.approx(333, rel=0.2)      # LED (CFD: no CTR on one pair)
    assert sorted(os.listdir(tmp_path / 'out' / 'models')).count('CNN_virtual_ch2.pt') == 1
    md = open(tmp_path / 'out' / 'results.md').read()
    assert all(f'## {p} (' in md for p in res)
