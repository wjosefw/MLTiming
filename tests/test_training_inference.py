import json

import numpy as np
import pytest
import torch

from mltiming.config import Config, load_config
from mltiming.inference import load_checkpoint, predict, time_of_flight
from mltiming.models import CNN, MLP, build_model
from mltiming.training import train_model

from conftest import delay, make_copies, make_pulses


def test_models_take_crops_with_or_without_channel_axis():
    cnn = CNN(13).eval()
    x = torch.rand(4, 13)
    assert torch.equal(cnn(x), cnn(x[:, None, :])) and cnn(x).shape == (4, 1)
    assert MLP(n_inputs = 3, n_neurons = 8)(torch.rand(4, 3)).shape == (4, 1)
    with pytest.raises(ValueError):
        build_model({'model_type': 'RNN', 'before_samples': 8, 'after_samples': 5})


def test_config_from_yaml(tmp_path):
    path = tmp_path / 'c.yaml'
    path.write_text('epochs: 7\ntime_step: 0.1\n')
    cfg = load_config(str(path), seed = 3, model_type = None)
    assert (cfg.epochs, cfg.seed, cfg.model_type) == (7, 3, 'CNN')
    assert (cfg.before, cfg.after, cfg.max_delay_ns) == (None, None, None)     # measured at training
    path.write_text('time_step: 0.1\nbefore_ns: 1.6\nafter_ns: 1.0\n')
    assert (load_config(str(path)).before, load_config(str(path)).after) == (16, 10)
    with pytest.raises(ValueError, match = 'time_step'):
        Config(before_ns = 1.6).before
    with pytest.raises(ValueError, match = 'time_step'):
        train_model(make_pulses(20), make_pulses(20), Config(epochs = 1))
    path.write_text('epoch: 7\n')
    with pytest.raises(ValueError, match = 'unknown config key'):
        load_config(str(path))
    path.write_text('learning_rate: 1e-4\nepochs: "20"\nnum_neurons: 8\n')          # YAML reads 1e-4 as a string
    cfg = load_config(str(path))
    assert (cfg.learning_rate, cfg.epochs, cfg.setting('num_neurons')) == (1e-4, 20, 8)
    for bad, match in (('epochs: 2.5', 'epochs must be a whole number'), ('learning_rate: fast', 'learning_rate must be'),
                       ('num_neurons: many', 'num_neurons must be'), ('model_type: RNN', 'model_type must be one of'),
                       ('epochs: 0', 'epochs must be greater than 0'), ('time_step: -0.2', 'time_step must be greater'),
                       ('threshold: 10', 'threshold must be between 0 and 1')):
        path.write_text(bad + '\n')
        with pytest.raises(ValueError, match = match):
            load_config(str(path))


@pytest.mark.parametrize('model_type', ['CNN', 'MLPWAVE', 'MLP'])
def test_train_save_and_predict(tmp_path, model_type):
    train, val, test = make_pulses(300, seed = 1), make_pulses(100, seed = 2), make_pulses(50, seed = 3)
    cfg = Config(time_step = 0.2, epochs = 2, model_type = model_type)
    model, metadata, history = train_model(train, val, cfg, name = 'm', output_dir = str(tmp_path),
                                           figures_dir = str(tmp_path / 'fig'), device = torch.device('cpu'))
    assert (tmp_path / 'm.pt').exists() and json.load(open(tmp_path / 'm.json'))['model_type'] == model_type
    assert history['val_predictions'].shape == (2, 100, 2)
    times = predict(str(tmp_path / 'm'), test)
    assert times.shape == (50,) and np.all(np.isfinite(times))
    # A whole-sample delay of the record moves the crop with it: the time moves by exactly that delay
    delayed = delay(test, 4)
    np.testing.assert_allclose(predict(str(tmp_path / 'm.pt'), delayed) - times, 4 * 0.2, atol = 1e-6)


def test_checkpoint_without_extension_still_loads(tmp_path):
    train_model(make_pulses(200), make_pulses(50, seed = 1), Config(time_step = 0.2, epochs = 1), name = 'm',
                output_dir = str(tmp_path), figures_dir = str(tmp_path), device = torch.device('cpu'))
    (tmp_path / 'm.pt').rename(tmp_path / 'm')          # the format saved before MLTiming 0.1
    model, metadata = load_checkpoint(str(tmp_path / 'm'))
    assert metadata['model_type'] == 'CNN'


def test_time_of_flight_with_shared_and_separate_checkpoints(tmp_path):
    a, b = make_pulses(200, seed = 1), make_pulses(200, decay = 12.0, seed = 2)
    train_model(a, make_pulses(50, seed = 3), Config(time_step = 0.2, epochs = 1), name = 'a', output_dir = str(tmp_path),
                figures_dir = str(tmp_path), device = torch.device('cpu'))
    loaded = load_checkpoint(str(tmp_path / 'a'))
    t0, t1, tof = time_of_flight(loaded, a, b)
    np.testing.assert_allclose(tof, t0 - t1)
    _, _, tof2 = time_of_flight([str(tmp_path / 'a')] * 2, a, b)
    np.testing.assert_allclose(tof, tof2)
    with pytest.raises(ValueError, match = 'numbers of events'):
        time_of_flight(loaded, a, b[:10])
    np.testing.assert_allclose(time_of_flight(loaded, a, b, time_step = 0.2)[2], tof)
    with pytest.raises(ValueError, match = 'trained at 0.2 ns'):
        time_of_flight(loaded, a, b, time_step = 0.4)
    with pytest.raises(ValueError, match = 'trained at 0.2 ns'):
        predict(loaded, a[:, ::2], time_step = 0.4)


def test_window_is_measured_unless_set(tmp_path):
    train, val = make_pulses(200, seed = 1), make_pulses(50, seed = 2)
    kw = dict(output_dir = str(tmp_path), figures_dir = str(tmp_path), device = torch.device('cpu'))
    _, measured, _ = train_model(train, val, Config(time_step = 0.2, epochs = 1), name = 'auto', **kw)
    assert measured['window'] == 'measured' and measured['baseline_noise'] > 0
    assert measured['before_samples'] >= 4 and measured['after_samples'] >= 2 and measured['max_delay_ns'] >= 0.2
    _, fixed, _ = train_model(train, val, Config(time_step = 0.2, epochs = 1, before_ns = 1.6, after_ns = 1.0, max_delay_ns = 1.0),
                              name = 'fixed', **kw)
    assert fixed['window'] == 'config'
    assert (fixed['before_samples'], fixed['after_samples'], fixed['max_delay_ns']) == (8, 5, 1.0)


def test_pulses_become_timed_copy_records():
    """Every pair generator gets [timed, copy] records: virtual pairs use the pulse as its own copy, real pairs the
    recorded one."""
    from mltiming.pairs import pair_type
    x = make_copies(20)
    virtual, real = pair_type('virtual'), pair_type('real')
    np.testing.assert_array_equal(virtual.records(x), np.stack([x[:, :, 0]] * 2, -1))      # a recorded copy is ignored
    np.testing.assert_array_equal(virtual.records(x[:, :, 0]), virtual.records(x))
    np.testing.assert_array_equal(real.records(x), x)
    with pytest.raises(ValueError, match = 'recorded copy'):
        real.records(x[:, :, 0])


def test_train_on_real_pairs(tmp_path):
    train, val = make_copies(300, seed = 1), make_copies(100, seed = 2)
    kw = dict(output_dir = str(tmp_path), figures_dir = str(tmp_path), device = torch.device('cpu'))
    _, meta, history = train_model(train, val, Config(time_step = 0.2, epochs = 2, pairs = 'real', settings = {'copy_delay_ns': 1.13}),
                                   name = 'real', **kw)
    assert meta['pairs'] == 'real' and meta['copy_delay_ns'] == 1.13
    assert all(v == pytest.approx(1.13, abs = 0.02) for v in meta['copy_delay_measured_ns'].values())
    assert history['val_predictions'].shape == (2, 100, 2)
    times = predict(str(tmp_path / 'real'), make_copies(50, seed = 3)[:, :, 0])   # times one channel, like any model
    assert times.shape == (50,) and np.all(np.isfinite(times))
    _, virtual, _ = train_model(make_pulses(200), make_pulses(50, seed = 1), Config(time_step = 0.2, epochs = 1), name = 'v', **kw)
    assert virtual['pairs'] == 'virtual' and 'copy_delay_ns' not in virtual


def test_real_pairs_check_the_given_copy_delay(tmp_path):
    kw = dict(output_dir = str(tmp_path), figures_dir = str(tmp_path), device = torch.device('cpu'))
    train, val = make_copies(200, seed = 1), make_copies(50, seed = 2)
    with pytest.raises(ValueError, match = 'need copy_delay_ns'):
        train_model(train, val, Config(time_step = 0.2, epochs = 1, pairs = 'real'), **kw)
    with pytest.raises(ValueError, match = 'one per detector'):
        train_model(train, val, Config(time_step = 0.2, epochs = 1, pairs = 'real', settings = {'copy_delay_ns': [1.13, 1.0]}), **kw)
    with pytest.warns(UserWarning, match = 'differ by more than'):             # the cable says 1.05, the data 1.13
        train_model(train, val, Config(time_step = 0.2, epochs = 1, pairs = 'real', settings = {'copy_delay_ns': 1.05}), name = 'off', **kw)
    with pytest.warns(UserWarning, match = 'same phase'):                      # 5 whole samples
        train_model(make_copies(200, delay_ns = 1.0, seed = 4), make_copies(50, delay_ns = 1.0, seed = 5),
                    Config(time_step = 0.2, epochs = 1, pairs = 'real', settings = {'copy_delay_ns': [1.0]}), name = 'locked', **kw)
    shaped = make_copies(200, seed = 6)                                        # a slower copy: delay depends on level
    slow = make_copies(200, rise = 1.6, seed = 6)
    shaped[:, :, 1] = slow[:, :, 1]
    with pytest.warns(UserWarning, match = 'another shape'):
        train_model(shaped, shaped[:50], Config(time_step = 0.2, epochs = 1, pairs = 'real', settings = {'copy_delay_ns': 1.13}), name = 'shape', **kw)


def test_pairs_and_pulse_shapes_must_match(tmp_path):
    kw = dict(output_dir = str(tmp_path), figures_dir = str(tmp_path), device = torch.device('cpu'))
    with pytest.raises(ValueError, match = r'\(N, M, 2\)'):
        train_model(make_pulses(100), make_pulses(50, seed = 1),
                    Config(time_step = 0.2, epochs = 1, pairs = 'real', settings = {'copy_delay_ns': 1.0}), **kw)
    three = np.concatenate([make_copies(100), make_pulses(100)[:, :, None]], -1)
    with pytest.raises(ValueError, match = r'\[timed, copy\] records'):
        train_model(three, three[:50], Config(time_step = 0.2, epochs = 1), **kw)
    with pytest.raises(ValueError, match = 'virtual'):
        train_model(make_pulses(100), make_pulses(50, seed = 1), Config(time_step = 0.2, epochs = 1, pairs = 'cable'), **kw)


def test_pulses_without_a_crossing(tmp_path, capsys):
    """Training leaves out pulses that never cross the threshold (and stops if most don't); inference gives them NaN."""
    train = make_pulses(300, seed = 1)
    train[:5] = 0.001 * np.random.default_rng(0).standard_normal((5, train.shape[1]))     # no pulse in 5 records
    model, metadata, _ = train_model(train, make_pulses(100, seed = 2), Config(time_step = 0.2, epochs = 1), name = 'm',
                                     output_dir = str(tmp_path), figures_dir = str(tmp_path), device = torch.device('cpu'))
    assert '5 of 300 pulses never cross' in capsys.readouterr().out
    decays = np.exp(-0.01 * np.arange(train.shape[1]))[None].repeat(200, 0).astype(np.float32)   # no rising edge
    with pytest.raises(ValueError, match = 'only 100 of 300 pulses cross'):
        train_model(np.concatenate([make_pulses(100), decays]), make_pulses(100, seed = 2),
                    Config(time_step = 0.2, epochs = 1), name = 'm', output_dir = str(tmp_path), figures_dir = str(tmp_path))
    with pytest.raises(ValueError, match = 'negative'):
        train_model(-make_pulses(100), make_pulses(100, seed = 2), Config(time_step = 0.2, epochs = 1))
    with pytest.raises(ValueError, match = 'no pulses'):
        train_model(make_pulses(100), make_pulses(100)[:0], Config(time_step = 0.2, epochs = 1))
    test = make_pulses(50, seed = 3)
    test[7] = 0.0
    with pytest.warns(UserWarning, match = '1 of 50 pulses never cross'):
        times = predict((model, metadata), test)
    assert np.isnan(times[7]) and np.isfinite(np.delete(times, 7)).all()
    np.testing.assert_allclose(np.delete(times, 7), predict((model, metadata), np.delete(test, 7, axis = 0)))


def test_training_learns_sub_sample_timing(tmp_path):
    """A short training must time below the sampling step: pulses jittered by 0.02 ns (a tenth of a sample), CTR of
    perfect timing 67 ps. Trained (40 epochs, ~10 s on a CPU) the model matches the best LED (67.5 vs 68 ps); an
    untrained one times every event at its edge sample, a near-zero 'CTR' (0.4 ps) that the lower bound rejects."""
    from mltiming.analysis import coincidence_resolution
    from mltiming.synthetic import make_coincidences
    from mltiming.traditional import leading_edge_time
    model, metadata, history = train_model(make_pulses(2000, seed = 1, onset = 2), make_pulses(500, seed = 2, onset = 2),
                                           Config(time_step = 0.2, epochs = 40), name = 'm', output_dir = str(tmp_path),
                                           figures_dir = str(tmp_path), device = torch.device('cpu'), log_every = 100)
    assert history['val_loss'][-1] < 0.1 * history['val_loss'][0]
    test = make_coincidences(4000, sigma_ns = 0.02, seed = 20, onset = 2)
    led = min(coincidence_resolution(leading_edge_time(test[:, :, 0], 0.2, f) - leading_edge_time(test[:, :, 1], 0.2, f))[1].fwhm
              for f in np.arange(0.02, 0.31, 0.01))
    ctr = coincidence_resolution(time_of_flight((model, metadata), test[:, :, 0], test[:, :, 1])[2])[1].fwhm
    assert 0.5 * led < ctr < 1.1 * led


def test_a_registered_pair_generator(tmp_path):
    """A pair generator added with register_pairs is accepted by the config and train_model; with redraw it draws
    new training pairs every epoch, and what its fit returns goes into the checkpoint metadata."""
    from mltiming.pairs import PAIRS, VirtualPairs, register_pairs

    calls = []

    @register_pairs
    class Counting(VirtualPairs):
        name = 'counting'
        redraw = True

        def fit(self, train_pulses):
            return {'counting': {'pulses': len(train_pulses)}}

        def draw(self, pulses, split = 'train'):
            calls.append(split)
            return super().draw(pulses, split)

    try:
        cfg = load_config(None, time_step = 0.2, epochs = 3, pairs = 'counting')
        model, metadata, _ = train_model(make_pulses(200), make_pulses(50, seed = 1), cfg, name = 'c',
                                         output_dir = str(tmp_path), figures_dir = str(tmp_path),
                                         device = torch.device('cpu'))
        assert calls == ['train', 'val', 'train', 'train']          # first epoch's pairs, validation, then 2 redraws
        saved = json.load(open(tmp_path / 'c.json'))
        assert saved['pairs'] == 'counting' and saved['counting'] == {'pulses': 200}
        assert np.isfinite(predict((model, metadata), make_pulses(20, seed = 2))).all()
    finally:
        PAIRS.pop('counting')
    with pytest.raises(ValueError, match = 'pairs must be one of'):
        load_config(None, pairs = 'counting')


def test_kan_inputs_must_match_the_moments():
    with pytest.raises(ValueError, match = 'kan_architecture starts with 4'):
        train_model(make_pulses(100), make_pulses(50, seed = 1),
                    Config(time_step = 0.2, epochs = 1, model_type = 'KAN', settings = {'kan_architecture': [4, 5, 1, 1]}))



def test_a_setting_of_another_model_type_is_ignored_with_a_warning():
    with pytest.warns(UserWarning, match = 'num_neurons = 64 is ignored'):
        load_config(None, model_type = 'CNN', num_neurons = 64)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        load_config(None, model_type = 'CNN', num_neurons = 16)          # its default: says nothing
        load_config(None, model_type = 'MLP', num_neurons = 64)
