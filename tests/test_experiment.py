"""mltiming prepare / train / infer on one experiment file, end to end on synthetic events (CPU, a few epochs)."""
import json
import os

import numpy as np
import pytest

from mltiming import reference as R
from mltiming.cli import main
from mltiming.inference import predict
from test_prepare import spectrum, write_yaml
from test_reference import SIGMA, TS, pulses

BASE = dict(data='run.npy', out='out', time_step=0.2, pairs='regular', detectors={'ch0': 0, 'ch1': 1}, n_train=600,
            n_val=150, epochs=2)


def events(tmp_path, n=4000, k=2, seed=0):
    """k detectors, photopeak spectra, a common onset and SIGMA of jitter each: CTR 333 ps."""
    rng = np.random.default_rng(seed)
    t0 = 60 + rng.uniform(0, 20, n)
    x = np.stack([spectrum(n, rng)[:, None] * pulses(t0 + rng.normal(0, SIGMA / TS, n), rng) for _ in range(k)], -1)
    np.save(tmp_path / 'run.npy', x.astype(np.float32))


def run(*commands):
    for c in commands:
        main(list(c))


def test_prepare_train_infer(tmp_path, capsys):
    events(tmp_path)
    path = write_yaml(tmp_path, **BASE)
    run(['prepare', path], ['train', path], ['infer', path])
    out = tmp_path / 'out'
    res = json.load(open(out / 'results_CNN_regular.json'))['ch0 - ch1']
    assert [r['method'] for r in res['methods']] == ['LED', 'CFD', 'CNN, regular pairs']
    for d in ('ch0', 'ch1'):                              # each detector's own model settings
        meta = json.load(open(out / 'models' / f'CNN_regular_{d}.json'))
        assert f"{d}: 2 epochs, window {meta['before_samples']} + {meta['after_samples']} samples" in res['methods'][2]['setting']
    assert res['methods'][0]['ctr_held_out'] == pytest.approx(333, rel=0.15)      # LED
    assert res['methods'][1]['ctr_held_out'] == pytest.approx(333, rel=0.15)      # CFD
    assert {'results_CNN_regular.md', 'results_CNN_regular.png', 'reference.json', 'reference.png',
            'test_ch0_ch1.npz'} <= set(os.listdir(out))

    # another model type: trained beside the first; infer times the one the file names
    ckpt = out / 'models' / 'CNN_regular_ch0.pt'
    stamp = ckpt.stat().st_mtime_ns
    path = write_yaml(tmp_path, **BASE, model_type='MLP')
    run(['train', path], ['infer', path])
    assert ckpt.stat().st_mtime_ns == stamp and (out / 'models' / 'MLP_regular_ch1.pt').exists()
    assert json.load(open(out / 'results_MLP_regular.json'))['ch0 - ch1']['methods'][2]['method'] == 'MLP, regular pairs'
    assert (out / 'results_CNN_regular.md').exists()                       # the first model's results stay

    # new data: every detector timed, the CTR printed; files only with --output
    capsys.readouterr()
    before = set(tmp_path.rglob('*'))
    main(['infer', path, '--data', str(tmp_path / 'run.npy')])
    assert 'ch0 - ch1: CTR' in capsys.readouterr().out and set(tmp_path.rglob('*')) == before
    main(['infer', path, '--data', str(tmp_path / 'run.npy'), '--output', str(tmp_path / 't.npz')])
    t = np.load(tmp_path / 't.npz')
    assert sorted(t.files) == ['ch0', 'ch1'] and len(t['ch0']) == 4000
    np.save(tmp_path / 'one.npy', np.load(tmp_path / 'run.npy')[:, :, :1])
    with pytest.raises(SystemExit, match='channel 1 of the detectors: the data have 1 channel'):
        main(['infer', path, '--data', str(tmp_path / 'one.npy')])


def test_every_setting_is_checked_first(tmp_path):
    events(tmp_path)
    for extra, match in [(dict(model_type='RNN'), 'model_type must be one of'), (dict(pairs='splice'), 'pairs must be one of'),
                         (dict(epochz=1), 'unknown config key'), (dict(epochs='many'), 'epochs must be'),
                         (dict(time_step='0.2ns'), 'time_step must be a number'), (dict(detectors=[0, 1]), 'detectors must be'),
                         (dict(n_train=0), 'n_train must be greater than 0'),
                         (dict(time_step=None), '`time_step` is required'), (dict(out=None), '`out` is required')]:
        with pytest.raises(SystemExit, match=match):
            main(['prepare', write_yaml(tmp_path, **{k: v for k, v in {**BASE, **extra}.items() if v is not None})])
    assert not (tmp_path / 'out').exists()


def test_commands_in_order(tmp_path):
    events(tmp_path)
    path = write_yaml(tmp_path, **BASE)
    with pytest.raises(SystemExit, match='run `mltiming prepare'):
        main(['train', path])
    main(['prepare', path])
    with pytest.raises(SystemExit, match='run `mltiming train'):
        main(['infer', path])
    with pytest.raises(SystemExit, match=r'prepared with other settings: time_step \(0.2 there, 0.4 now\)'):
        main(['train', write_yaml(tmp_path, **{**BASE, 'time_step': 0.4})])
    with pytest.raises(SystemExit, match=r'n_train \(\d+ there, 100 now\).*mltiming prepare'):
        main(['infer', write_yaml(tmp_path, **{**BASE, 'n_train': 100})])
    with pytest.raises(SystemExit, match='channel 0 is given twice'):
        main(['prepare', write_yaml(tmp_path, **{**BASE, 'detectors': {'A': 0, 'B': 0}})])
    with pytest.raises(SystemExit, match='pairs must be one of'):
        main(['train', write_yaml(tmp_path, **{**BASE, 'pairs': 'real'})])
    with pytest.raises(SystemExit, match='prepared with other settings: detectors'):
        main(['train', write_yaml(tmp_path, **{**BASE, 'detectors': {'B': 1, 'A': 0}})])
    with pytest.raises(SystemExit, match='`detectors` is required'):
        main(['prepare', write_yaml(tmp_path, **{**BASE, 'detectors': None})])
    with pytest.raises(SystemExit, match='`pairs` is required: regular'):
        main(['prepare', write_yaml(tmp_path, **{**BASE, 'pairs': None})])
    with pytest.raises(SystemExit, match='--output goes with --data'):
        main(['infer', path, '--output', 'x.npz'])


def test_every_detector_pair(tmp_path):
    """Three detectors: one model each, every pair timed on its own test coincidences."""
    events(tmp_path, k=3, seed=1)
    path = write_yaml(tmp_path, **{**BASE, 'n_train': 400, 'n_val': 100, 'detectors': {'ch0': 0, 'ch1': 1, 'ch2': 2}})
    run(['prepare', path], ['train', path], ['infer', path])
    res = json.load(open(tmp_path / 'out' / 'results_CNN_regular.json'))
    info = json.load(open(tmp_path / 'out' / 'info.json'))
    assert list(res) == ['ch0 - ch1', 'ch0 - ch2', 'ch1 - ch2']
    for pair, r in res.items():
        assert [m['method'] for m in r['methods']] == ['LED', 'CFD', 'CNN, regular pairs']
        assert r['coincidences'] == info['test'][pair]['n']
        assert r['methods'][0]['ctr_held_out'] == pytest.approx(333, rel=0.2)      # LED (CFD: no CTR on one pair)
    md = open(tmp_path / 'out' / 'results_CNN_regular.md').read()
    assert all(f'## {p} (' in md for p in res)


def test_ctr_every_epoch(tmp_path):
    """ctr_every: the validation coincidences timed during training, the CTR curve written; training unchanged, the
    last epoch's CTR that of the saved models on them; one detector refused before training."""
    events(tmp_path)
    path = write_yaml(tmp_path, **{**BASE, 'epochs': 5})
    run(['prepare', path], ['train', path])
    models = tmp_path / 'out' / 'models'
    plain = (models / 'CNN_regular_ch0.pt').read_bytes()
    path = write_yaml(tmp_path, **{**BASE, 'epochs': 5, 'ctr_every': 2})
    run(['train', path], ['infer', path])
    assert (models / 'CNN_regular_ch0.pt').read_bytes() == plain                  # same training
    t = np.load(models / 'CNN_regular_ch0_ctr_times.npz')
    val = np.load(tmp_path / 'out' / 'val_ch0_ch1.npz')['data']
    assert t['epochs'].tolist() == [2, 4, 5] and t['ch0 - ch1'].shape == (3, len(val))
    curve = json.load(open(models / 'CNN_regular_ctr_epochs.json'))['ch0 - ch1']
    tof = (predict(str(models / 'CNN_regular_ch0'), val[:, :, 0]) - predict(str(models / 'CNN_regular_ch1'), val[:, :, 1]))
    assert curve['epochs'] == [2, 4, 5] and curve['ctr'][-1] == pytest.approx(R.ctr(tof)[0], abs=0.05)
    assert (models / 'figures' / 'CNN_regular_ctr_epochs.png').exists()
    path = write_yaml(tmp_path, **{**BASE, 'epochs': 7, 'ctr_every': 2})          # more epochs: the run continues
    run(['train', path])
    assert np.load(models / 'CNN_regular_ch0_ctr_times.npz')['epochs'].tolist() == [2, 4, 5, 6, 7]
    assert json.load(open(models / 'CNN_regular_ctr_epochs.json'))['ch0 - ch1']['epochs'] == [2, 4, 5, 6, 7]
    run(['train', write_yaml(tmp_path, **{**BASE, 'epochs': 5})])                 # trained again without: no stale times
    assert not (models / 'CNN_regular_ch0_ctr_times.npz').exists()

    np.save(tmp_path / 'run.npy', np.load(tmp_path / 'run.npy')[:, :, :1])
    path = write_yaml(tmp_path, **{**BASE, 'epochs': 5, 'ctr_every': 2, 'out': 'one', 'detectors': {'ch0': 0}})
    main(['prepare', path])
    with pytest.raises(SystemExit, match='ctr_every: one detector'):
        main(['train', path])
    with pytest.raises(SystemExit, match='ctr_every must be greater than 0'):
        main(['train', write_yaml(tmp_path, **{**BASE, 'ctr_every': 0})])


def test_config_prints_an_experiment_file(tmp_path, capsys):
    from mltiming.config import Config, load_config
    main(['config'])
    path = tmp_path / 'experiment.yaml'
    text = capsys.readouterr().out
    assert '\npairs: null ' in text and 'required' in text.split('\npairs:')[1].split('\n')[0]
    path.write_text(text.replace('\npairs: null ', '\npairs: regular '))     # the one choice the template leaves open
    cfg = load_config(str(path))
    assert cfg == Config(pairs = 'regular')                 # every training setting, at its default
    text = path.read_text()
    assert all(f'\n{k}:' in text for k in ('data', 'out', 'n_train', 'n_val', 'gate'))


def test_input_errors_are_one_line_messages(tmp_path):
    events(tmp_path)
    np.save(tmp_path / 'run.npy', -np.load(tmp_path / 'run.npy'))
    with pytest.raises(SystemExit, match='mltiming prepare: error: .*negative'):
        main(['prepare', write_yaml(tmp_path, **BASE)])
