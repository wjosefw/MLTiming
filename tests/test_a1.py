"""A1 pairs (mltiming.a1, pairs: A1), on synthetic pulses, CPU."""
import json

import numpy as np
import pytest
import torch

import mltiming.a1 as A1
from mltiming.cli import main
from mltiming.config import Config, load_config
from mltiming.inference import predict
from mltiming.synthetic import make_coincidences, make_pulses
from mltiming.training import train_model


def test_A1_is_built_in():
    assert load_config(None, pairs='A1').pairs == 'A1'


@pytest.mark.parametrize('model_type', ['CNN', 'MLP'])
def test_train_with_A1_pairs(tmp_path, model_type, monkeypatch):
    """Settings measured on the singles and stored, pairs redrawn every epoch."""
    draws = []
    real_call = A1.A1Draws.__call__

    def counted(self, generator=None):
        pairs, labels = real_call(self, generator)
        draws.append(labels.cpu().numpy().copy())
        return pairs, labels
    monkeypatch.setattr(A1.A1Draws, '__call__', counted)
    cfg = Config(time_step=0.2, epochs=3, pairs='A1', model_type=model_type)
    model, metadata, _ = train_model(make_pulses(600, onset=2, seed=1), make_pulses(200, onset=2, seed=2), cfg,
                                     name='m', output_dir=str(tmp_path), device=torch.device('cpu'))
    saved = json.load(open(tmp_path / 'm.json'))
    assert saved['pairs'] == 'A1' and 0 < saved['a1']['pivot_lo'] < saved['a1']['pivot_hi'] == 0.05
    assert 0 < saved['a1']['ratio_spread'] < 1 and saved['a1']['ratio_range_99'][0] < 1 < saved['a1']['ratio_range_99'][1]
    assert 'ratios' not in saved['a1']
    assert len(draws) == 4                                    # train, validation, then a new draw for epochs 2 and 3
    assert not np.array_equal(draws[0], draws[2])
    assert np.isfinite(predict((model, metadata), make_pulses(50, onset=2, seed=3))).all()


def test_A1_needs_a_baseline_longer_than_the_crop(tmp_path):
    with pytest.raises(ValueError, match='record more baseline'):
        train_model(make_pulses(300, onset=2, seed=1, start=np.full(300, 3.0)), make_pulses(100, onset=2, seed=2),
                    Config(time_step=0.2, epochs=1, pairs='A1', baseline_samples=10, before_ns=1.6,
                           after_ns=1.0, max_delay_ns=1.0), output_dir=str(tmp_path),
                    device=torch.device('cpu'))


def test_A1_pivot_range_ends_at_the_noise_point_if_that_is_higher():
    x = make_pulses(400, onset=2, noise=0.02, seed=1)          # 3 sd = 6 %, above the 5 % timing level
    s = A1.a1_settings(x, 0.3, ts=0.2)
    assert s['pivot_lo'] > 0.05 and s['pivot_hi'] == s['pivot_lo']
    quiet = A1.a1_settings(make_pulses(400, onset=2, seed=1), 0.3, ts=0.2)
    assert quiet['pivot_lo'] < 0.05 and quiet['pivot_hi'] == 0.05


def test_A1_stretches_only_above_the_pivot():
    """With every rise-time ratio 2 and no noise, a member is the delayed pulse up to its pivot and slower above it."""
    x = make_pulses(300, onset=2, noise=0.0, seed=1)
    s = A1.a1_settings(x + np.random.default_rng(0).normal(0, 0.002, x.shape), 0.3, ts=0.2)
    s['ratios'] = np.array([2.0])
    before, after = 8, 5
    draws = A1.A1Draws(x, before, after, 0.2, 0.0, s, np.zeros((10, before + after), np.float32))
    pairs, labels = draws(torch.Generator().manual_seed(0))
    assert (labels == 0).all()
    start = draws.start.long()[:, None] + torch.arange(before + after)[None]
    plain = draws.raw[torch.arange(len(draws))[:, None], start]
    foot = plain < s['pivot_lo']
    assert torch.allclose(pairs[..., 0][foot], plain[foot], atol=1e-6)
    high = plain > s['pivot_hi'] + 0.05
    assert high.any() and (pairs[..., 0][high] < plain[high] - 1e-4).all()


def test_experiment_with_A1_pairs(tmp_path):
    """mltiming prepare / train / infer with pairs: A1; regular pairs on the same prepared data."""
    np.save(tmp_path / 'run.npy', np.stack([np.random.default_rng(0).uniform(0.6, 1.4, 3000)[:, None] * c
                                            for c in make_coincidences(3000, seed=0, onset=2).transpose(2, 0, 1)], -1))
    path = tmp_path / 'experiment.yaml'
    base = 'data: run.npy\nout: out\ntime_step: 0.2\ndetectors: {ch0: 0, ch1: 1}\nn_train: 600\nn_val: 200\nepochs: 2\n'
    path.write_text(base + 'pairs: A1\n')
    for command in ('prepare', 'train', 'infer'):
        main([command, str(path)])
    res = json.load(open(tmp_path / 'out' / 'results_CNN_A1.json'))
    assert (tmp_path / 'out' / 'models' / 'figures' / 'CNN_A1_ch0_a1.png').exists()
    assert [r['method'] for r in next(iter(res.values()))['methods']] == ['LED', 'CFD', 'CNN, A1 pairs']
    path.write_text(base + 'pairs: regular\n')
    main(['train', str(path)])
    assert (tmp_path / 'out' / 'models' / 'CNN_A1_ch0.pt').exists() and (tmp_path / 'out' / 'models' / 'CNN_regular_ch0.pt').exists()


def test_A1_run_continues_exactly(tmp_path):
    """2 then 4 epochs give the model of 4 in one go (CPU)."""
    x, xv = make_pulses(600, onset=2, seed=1), make_pulses(200, onset=2, seed=2)
    kw = dict(name='m', device=torch.device('cpu'))
    straight = train_model(x, xv, Config(time_step=0.2, epochs=4, pairs='A1'), output_dir=str(tmp_path / 'one'), **kw)[0]
    train_model(x, xv, Config(time_step=0.2, epochs=2, pairs='A1'), output_dir=str(tmp_path / 'two'), **kw)
    resumed = train_model(x, xv, Config(time_step=0.2, epochs=4, pairs='A1'), output_dir=str(tmp_path / 'two'), **kw)[0]
    for a, b in zip(straight.state_dict().values(), resumed.state_dict().values()):
        assert torch.equal(a, b)


def test_crop_end_level_is_the_measured_one():
    """For the measured crop, the level A1 reads the rise times to is window_from_singles' end_level."""
    from mltiming.preprocessing import crop_end_level, window_from_singles
    x = make_pulses(400, onset=2, seed=1)
    w = window_from_singles(x, 0.2)
    assert crop_end_level(x, w['after']) == w['end_level']
    assert crop_end_level(x, w['after'] + 2) > w['end_level']
