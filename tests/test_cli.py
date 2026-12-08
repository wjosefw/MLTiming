import json

import numpy as np
import pytest

from mltiming.cli import main


def config(tmp_path, text = ''):
    """A training config file: 0.2 ns, 1 epoch, plus `text`."""
    path = tmp_path / 'cfg.yaml'
    path.write_text('time_step: 0.2\nepochs: 1\n' + text)
    return str(path)


def run_train(files, out, *extra, cfg = None):
    main(['train', '--config', cfg or config(out.parent), '--data', *files['train'], '--val-data', *files['val'],
          '--output-dir', str(out), *extra])


def split_channels(path, tmp_path, split):
    """The two channels of an (N, M, 2) file as two (N, M) files."""
    data = np.load(path)
    paths = [str(tmp_path / f'det{k}_{split}.npy') for k in (0, 1)]
    for k in (0, 1):
        np.save(paths[k], data[:, :, k])
    return paths


def test_coincidence_file_and_two_files_give_the_same_tof(coincidence_files, tmp_path, monkeypatch, capsys):
    out = tmp_path / 'models'
    run_train({s: [coincidence_files[s]] for s in ('train', 'val')}, out)
    assert (out / 'CNN_virtual_ch0.pt').exists() and (out / 'CNN_virtual_ch1.pt').exists() and (out / 'figures').is_dir()

    one = tmp_path / 'one.txt'
    main(['infer', '--time-step', '0.2', '--checkpoint', str(out / 'CNN_virtual_ch0'), str(out / 'CNN_virtual_ch1'),
          '--data', coincidence_files['test'], '--output', str(one)])
    two = tmp_path / 'two.txt'
    main(['infer', '--time-step', '0.2', '--checkpoint', str(out / 'CNN_virtual_ch0'), str(out / 'CNN_virtual_ch1'),
          '--data', *split_channels(coincidence_files['test'], tmp_path, 'test'), '--output', str(two)])
    a, b = np.loadtxt(one), np.loadtxt(two)
    assert a.shape == (200, 3) and (tmp_path / 'one.png').exists()
    np.testing.assert_allclose(a, b)

    # without --output: the CTR is printed, nothing is written
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob('*'))
    main(['infer', '--time-step', '0.2', '--checkpoint', str(out / 'CNN_virtual_ch0'), str(out / 'CNN_virtual_ch1'),
          '--data', coincidence_files['test']])
    assert 'CTR (FWHM)' in capsys.readouterr().out and set(tmp_path.rglob('*')) == before


def test_train_one_detector_per_file_and_shared(coincidence_files, tmp_path):
    files = {s: split_channels(coincidence_files[s], tmp_path, s) for s in ('train', 'val')}
    out = tmp_path / 'models'
    run_train(files, out)
    assert (out / 'CNN_virtual_det0_train.pt').exists() and (out / 'CNN_virtual_det1_train.pt').exists()
    run_train(files, out, '--shared')
    assert (out / 'CNN_virtual_shared.pt').exists()
    single = tmp_path / 'single.txt'
    main(['infer', '--time-step', '0.2', '--checkpoint', str(out / 'CNN_virtual_shared'), '--data', coincidence_files['test'],
          '--channels', '1', '--output', str(single)])
    assert np.loadtxt(single).shape == (200,)
    shared = tmp_path / 'shared.txt'
    main(['infer', '--time-step', '0.2', '--checkpoint', str(out / 'CNN_virtual_shared'), '--data', coincidence_files['test'], '--output', str(shared)])
    np.testing.assert_allclose(np.loadtxt(shared)[:, 1], np.loadtxt(single))


def test_train_without_validation_files_holds_out_a_fraction(coincidence_files, tmp_path, capsys):
    main(['train', '--config', config(tmp_path), '--data', coincidence_files['train'], '--channels', '0',
          '--output-dir', str(tmp_path)])
    assert 'last 25 %' in capsys.readouterr().out and (tmp_path / 'CNN_virtual_ch0.pt').exists()
    main(['train', '--config', config(tmp_path), '--data', coincidence_files['train'], '--channels', '1', '--name', 'mine',
          '--output-dir', str(tmp_path)])
    assert (tmp_path / 'mine.pt').exists()


def test_infer_rejects_misaligned_files(coincidence_files, tmp_path):
    np.save(tmp_path / 'short.npy', np.load(coincidence_files['test'])[:50, :, 0])
    np.save(tmp_path / 'long.npy', np.load(coincidence_files['test'])[:, :, 1])
    with pytest.raises(SystemExit, match = 'different numbers of events'):
        main(['infer', '--time-step', '0.2', '--checkpoint', str(tmp_path / 'none'), '--data', str(tmp_path / 'short.npy'),
              str(tmp_path / 'long.npy'), '--output', str(tmp_path / 'p' / 't.txt')])
    assert not (tmp_path / 'p').exists()                  # nothing written before the input is checked


def test_train_real_pairs_from_a_four_channel_file(real_pair_files, tmp_path):
    out = tmp_path / 'models'
    files = {s: [real_pair_files[s]] for s in ('train', 'val')}
    run_train(files, out, cfg = config(tmp_path, 'pairs: real\ncopy_delay_ns: [1.13, -0.87]\n'))
    assert (out / 'CNN_real_ch0.pt').exists() and (out / 'CNN_real_ch2.pt').exists()
    meta = json.load(open(out / 'CNN_real_ch2.json'))
    assert meta['pairs'] == 'real' and meta['copy_delay_ns'] == -0.87
    tof = tmp_path / 'tof.txt'
    main(['infer', '--time-step', '0.2', '--checkpoint', str(out / 'CNN_real_ch0'), str(out / 'CNN_real_ch2'),
          '--data', real_pair_files['test'], '--channels', '0', '2', '--output', str(tof)])
    assert np.loadtxt(tof).shape == (200, 3)
    # channel 1 timed, channel 0 its copy
    run_train(files, out, '--channels', '1', '0', cfg = config(tmp_path, 'pairs: real\ncopy_delay_ns: -1.13\n'))
    assert json.load(open(out / 'CNN_real_ch1.json'))['copy_delay_ns'] == -1.13
    with pytest.raises(SystemExit, match = '1 values for 2 detector'):
        run_train(files, out, cfg = config(tmp_path, 'pairs: real\ncopy_delay_ns: [1.13]\n'))
    with pytest.raises(SystemExit, match = 'need copy_delay_ns'):
        run_train(files, out, cfg = config(tmp_path, 'pairs: real\n'))
    with pytest.raises(SystemExit, match = 'one value of each setting'):
        run_train(files, out, '--shared', cfg = config(tmp_path, 'pairs: real\ncopy_delay_ns: [1.13, -0.87]\n'))


def test_train_needs_the_time_step(coincidence_files, tmp_path):
    with pytest.raises(SystemExit, match = 'time_step'):
        main(['train', '--data', coincidence_files['train'], '--output-dir', str(tmp_path)])
    bad = tmp_path / 'bad.yaml'
    bad.write_text('time_step: 0.2ns\n')
    with pytest.raises(SystemExit, match = 'time_step must be a number'):
        main(['train', '--config', str(bad), '--data', coincidence_files['train']])


def test_infer_checks_the_time_step(coincidence_files, tmp_path, capsys):
    """A model only times data sampled at its own step: infer needs the data's step and refuses another one."""
    out = tmp_path / 'models'
    run_train({s: [coincidence_files[s]] for s in ('train', 'val')}, out)
    ckpts = [str(out / 'CNN_virtual_ch0'), str(out / 'CNN_virtual_ch1')]
    with pytest.raises(SystemExit, match = 'trained at 0.2 ns'):
        main(['infer', '--checkpoint', *ckpts, '--data', coincidence_files['test']])
    with pytest.raises(SystemExit, match = 'sampled at 0.4 ns'):
        main(['infer', '--checkpoint', *ckpts, '--data', coincidence_files['test'], '--time-step', '0.4'])


def test_npz_files_record_the_time_step(coincidence_files, tmp_path):
    """.npz files with a time_step: train needs no --time-step, infer checks it against the checkpoint."""
    files = {}
    for split in ('train', 'val', 'test'):
        files[split] = str(tmp_path / f'{split}.npz')
        np.savez(files[split], data = np.load(coincidence_files[split]), time_step = 0.2)
    out = tmp_path / 'models'
    one_epoch = tmp_path / 'one.yaml'
    one_epoch.write_text('epochs: 1\n')
    main(['train', '--config', str(one_epoch), '--data', files['train'], '--val-data', files['val'], '--output-dir', str(out)])
    assert json.load(open(out / 'CNN_virtual_ch0.json'))['time_step_ns'] == 0.2
    ckpts = [str(out / 'CNN_virtual_ch0'), str(out / 'CNN_virtual_ch1')]
    main(['infer', '--checkpoint', *ckpts, '--data', files['test'], '--output', str(tmp_path / 't.txt')])
    assert np.loadtxt(tmp_path / 't.txt').shape == (200, 3)
    coarse = str(tmp_path / 'coarse.npz')
    np.savez(coarse, data = np.load(coincidence_files['test'])[:, ::2], time_step = 0.4)
    with pytest.raises(SystemExit, match = 'sampled at 0.4 ns'):
        main(['infer', '--checkpoint', *ckpts, '--data', coarse])
    with pytest.raises(SystemExit, match = 'not the one the data files record'):
        main(['infer', '--checkpoint', *ckpts, '--data', files['test'], '--time-step', '0.4'])
    one_epoch.write_text('epochs: 1\ntime_step: 0.4\n')
    with pytest.raises(SystemExit, match = 'not the one the data files record'):
        main(['train', '--config', str(one_epoch), '--data', files['train'], '--val-data', files['val'],
              '--output-dir', str(out)])


def test_input_errors_are_one_line_messages(coincidence_files, tmp_path, capsys):
    """Bad input stops with a message, not a traceback; an event without a pulse is left out of the CTR."""
    neg = str(tmp_path / 'neg.npy')
    np.save(neg, -np.load(coincidence_files['train']))
    with pytest.raises(SystemExit, match = 'mltiming train: error: .*negative'):
        main(['train', '--config', config(tmp_path), '--data', neg, '--output-dir', str(tmp_path)])
    out = tmp_path / 'models'
    run_train({s: [coincidence_files[s]] for s in ('train', 'val')}, out)
    test = np.load(coincidence_files['test'])
    test[3, :, 1] = 0.0                                  # no pulse on one detector in event 3
    path = str(tmp_path / 'test.npy')
    np.save(path, test)
    with pytest.warns(UserWarning, match = 'never cross'):
        main(['infer', '--time-step', '0.2', '--checkpoint', str(out / 'CNN_virtual_ch0'), str(out / 'CNN_virtual_ch1'),
              '--data', path, '--output', str(tmp_path / 't.txt')])
    assert '1 of them without a timestamp' in capsys.readouterr().out
    assert np.isnan(np.loadtxt(tmp_path / 't.txt')[3, 1])



def test_config_command_prints_the_defaults(tmp_path, capsys):
    from mltiming.config import Config, declared_settings, load_config
    main(['config'])
    path = tmp_path / 'default.yaml'
    path.write_text(capsys.readouterr().out)
    cfg = load_config(str(path))
    defaults = Config()
    assert all(getattr(cfg, k) == getattr(defaults, k) for k in ('pairs', 'threshold', 'model_type', 'epochs',
                                                                 'learning_rate', 'seed', 'batch_size'))
    assert cfg.settings == declared_settings()            # every model and pair setting, at its default


def test_a_plugin_model_type_from_the_config(coincidence_files, tmp_path):
    """A model type registered by a plugin file trains from the config and times from its checkpoint alone."""
    import mltiming.config as C
    from mltiming.models import MODELS
    (tmp_path / 'linear.py').write_text(
        'import torch.nn as nn\n'
        'from mltiming.models import ModelType, register_model\n'
        '@register_model\n'
        'class Linear(ModelType):\n'
        '    name = "LINEAR"\n'
        '    settings = {"bias": True}\n'
        '    @classmethod\n'
        '    def build(cls, metadata):\n'
        '        return nn.Linear(metadata["before_samples"] + metadata["after_samples"], 1, bias = metadata["bias"])\n')
    out = tmp_path / 'models'
    try:
        run_train({s: [coincidence_files[s]] for s in ('train', 'val')}, out,
                  cfg = config(tmp_path, 'model_type: LINEAR\nbias: false\nplugins: [linear.py]\n'))
        meta = json.load(open(out / 'LINEAR_virtual_ch0.json'))
        assert meta['bias'] is False and meta['plugins'] == ['../linear.py']           # relative to the checkpoint
        MODELS.pop('LINEAR')
        C._LOADED.clear()                                   # as in a new session: infer loads the plugin itself
        main(['infer', '--time-step', '0.2', '--checkpoint', str(out / 'LINEAR_virtual_ch0'), str(out / 'LINEAR_virtual_ch1'),
              '--data', coincidence_files['test'], '--output', str(tmp_path / 't.txt')])
        assert np.loadtxt(tmp_path / 't.txt').shape == (200, 3)
    finally:
        MODELS.pop('LINEAR', None)
