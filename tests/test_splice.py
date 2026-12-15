"""Splice pairs (mltiming.splice, `pairs: splice`)."""
import json

import numpy as np
import torch

import mltiming.splice as S
from mltiming.config import Config, load_config
from mltiming.inference import predict
from mltiming.synthetic import make_pulses
from mltiming.training import train_model


def test_splice_is_built_in():
    assert load_config(None, pairs='splice').pairs == 'splice'


def test_train_with_splice_pairs(tmp_path, monkeypatch):
    """Junction range measured on the singles and stored, pairs redrawn every epoch, the figure drawn."""
    draws = []
    real_call = S.SpliceDraws.__call__

    def counted(self, generator=None):
        pairs, labels = real_call(self, generator)
        draws.append(labels.cpu().numpy().copy())
        return pairs, labels
    monkeypatch.setattr(S.SpliceDraws, '__call__', counted)
    cfg = Config(time_step=0.2, epochs=3, pairs='splice')
    model, metadata, _ = train_model(make_pulses(600, onset=2, seed=1), make_pulses(200, onset=2, seed=2), cfg,
                                     name='m', output_dir=str(tmp_path), device=torch.device('cpu'))
    saved = json.load(open(tmp_path / 'm.json'))['splice']
    assert 0 < saved['junction_lo'] < saved['junction_hi'] == 0.05 and saved['donor_share'] == S.DONOR_SHARE
    assert len(draws) == 4                                    # train, validation, then a new draw for epochs 2 and 3
    assert not np.array_equal(draws[0], draws[2])
    assert (tmp_path / 'figures' / 'm_splice.png').exists()
    assert np.isfinite(predict((model, metadata), make_pulses(50, onset=2, seed=3))).all()


def test_splice_members_share_the_foot_exactly_and_differ_above_the_junction():
    """Noise-free pulses, each with its own rise time, no noise segments: below the junction range the two members
    are the same pulse shifted by the label; above it they are two different pulses."""
    rises = np.random.default_rng(0).uniform(0.7, 1.3, 400)
    x = np.concatenate([make_pulses(1, onset=2, noise=0, rise=r, seed=i) for i, r in enumerate(rises)])
    settings = dict(sd=0.0, junction_lo=0.02, junction_hi=0.05)
    draws = S.SpliceDraws(x, 8, 5, 0.2, 1.0, settings, np.zeros((100, 13), np.float32))
    pairs, labels = (v.numpy() for v in draws(torch.Generator().manual_seed(0)))
    k = np.rint(labels / 0.2).astype(int)                       # member 0 is member 1 delayed by k samples
    foot = top = differ = 0
    for p, kn in zip(pairs, k):
        j = np.arange(max(0, kn), min(13, 13 + kn))
        a, b = p[j, 0], p[j - kn, 1]
        below = a < 0.02
        assert np.array_equal(a[below], b[below])
        foot += below.sum()
        high = (a > 0.1) & (b > 0.1)
        top += high.any()
        differ += (np.abs(a[high] - b[high]) > 1e-4).any()
    assert foot > 0 and differ > 0.9 * top > 0
