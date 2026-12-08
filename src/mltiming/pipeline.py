"""One command from a dataset YAML to the CTR table: prepare, LED / CFD reference, training, timing.

    mltiming run dataset.yaml

The dataset YAML is `mltiming prepare`'s (data, out, time_step, detectors, gates, ...; mltiming.prepare)
plus what to train, all optional:
  models   model types, one or more of CNN, MLPWAVE, MLP, KAN (default [CNN]); [] trains nothing (reference only)
  pairs    training pairs, one or more of virtual, real (detectors given as [timed, copy]) or any pair generator
           registered with mltiming.pairs.register_pairs (default [virtual])
  train    any other training setting (`mltiming config`: epochs, learning_rate, seed, copy_delay_ns for real pairs,
           one value or one per detector, ...); the time step and the threshold are the dataset's
  plugins  Python files (relative to the YAML file) or modules that register more model types or pair generators
Every model x pairs combination is trained once per detector on its own training singles and timed on the test
coincidences: `models: [CNN]` with the default pairs trains one CNN per detector.

  models: [CNN, MLP]
  pairs: [virtual, real]
  train: {epochs: 500}

Each step is skipped when its output exists and was made from the same settings and package version (out/run.json):
adding a model to the list trains only that one, and changing a dataset setting reruns everything after it.

Output in `out`: prepare's and reference's files, models/ (checkpoints and training figures), results.json and
results.md: for each detector pair, the CTR of LED, CFD and every model on the held-out half of its test coincidences
(the reference's settings are chosen on the other half) and on all of them.
"""
import hashlib
import itertools
import json
import os
import time
from dataclasses import asdict

import numpy as np

from . import __version__
from . import prepare as P
from . import reference as R
from .analysis import SUB_SAMPLE_CTR, suspicious_ctr
from .config import for_detectors, load_config, load_plugins, warn_unused_settings
from .models import model_type
from .pairs import pair_type

FROM_THE_DATASET = ('time_step', 'threshold', 'baseline_samples', 'model_type', 'pairs', 'plugins')   # not in `train`: the dataset's


def as_list(v, default):
    return list(default) if v is None else [v] if isinstance(v, str) else list(v)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, default=float)


def digest(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run_config(path):
    """(dataset cfg, events, models, pairs, training Config per (model, pairs, detector)) of a dataset YAML. Every
    setting is checked here, before any step runs."""
    cfg, events = P.load_dataset(path)
    plugins = load_plugins(cfg.pop('plugins', None) or [], os.path.dirname(cfg['yaml']))
    models = as_list(cfg.pop('models', None), ['CNN'])
    pairs = as_list(cfg.pop('pairs', None), ['virtual'])
    train = dict(cfg.pop('train', None) or {})
    if set(train) & set(FROM_THE_DATASET):
        raise ValueError(f'{path}: {sorted(set(train) & set(FROM_THE_DATASET))} in `train`: the time step, threshold, baseline '
                         'and plugins are the dataset file\'s, the model types and pairs its `models` and `pairs` lists')
    dets = cfg['detectors']
    if len(dets) < 2:
        raise ValueError(f'{path}: one detector, no coincidences to time (`mltiming prepare` alone prepares singles)')
    multi = [p for p in pairs if pair_type(p).records > 1]
    if multi and not all(isinstance(c, list) for c in dets.values()):
        raise ValueError(f'{path}: {multi} pairs need every detector as [timed, copy] channels')
    configs = {}
    for m, p in itertools.product(models, pairs):
        base = load_config(None, warn_unused=False, **train, time_step=cfg['time_step'], threshold=cfg['threshold'],
                           baseline_samples=cfg.get('baseline_samples'),
                           model_type=m, pairs=p, plugins=plugins)
        for d, c in zip(dets, for_detectors(base, len(dets))):
            configs[m, p, d] = c
    if configs:                          # a setting no listed model type or pairs reads
        warn_unused_settings(base.settings, [model_type(m) for m in models] + [pair_type(p) for p in pairs], f'{path}: ')
    return cfg, events, models, pairs, configs


def train_one(out, name, d, c, device):
    """Train detector d's model `name` with config c on its prepared singles; returns the checkpoint path."""
    from .training import train_model
    x = np.load(os.path.join(out, f'{d}_train.npz'))['data']
    xv = np.load(os.path.join(out, f'{d}_val.npz'))['data']
    if pair_type(c.pairs).records == 1 and x.ndim == 3:     # multi-record layout, trained on the timed channel alone
        x, xv = x[:, :, 0], xv[:, :, 0]
    models_dir = os.path.join(out, 'models')
    train_model(x, xv, c, name=name, output_dir=models_dir, detectors=[d], device=device)
    return os.path.join(models_dir, name)


def fmt(v, e):
    return '—' if not np.isfinite(v) else f'{v:.1f} ± {e:.1f}'


def table(results, time_step):
    """results.md: one table per detector pair."""
    lines = ['# CTR (ps, FWHM)', '',
             'Held-out half: the odd-numbered coincidences (LED and CFD settings chosen on the even ones). All events: '
             'every coincidence, as `mltiming infer`.', '']
    flagged = False
    for pair, rows in results.items():
        lines += [f"## {pair} ({rows['coincidences']} coincidences)", '',
                  '| Method | Setting | Held-out half | All events |', '|---|---|---|---|']
        for r in rows['methods']:
            mark = ''
            if r.get('flag'):
                mark, flagged = ' *', True
            lines.append(f"| {r['method']} | {r['setting']} | {fmt(r['ctr_held_out'], r['err_held_out'])} | "
                         f"{fmt(r['ctr_all'], r['err_all'])}{mark} |")
        lines.append('')
    if flagged:
        lines += ['\\* Not a timing resolution: the TOF sits on the sampling grid, or the CTR is below '
                  f'{SUB_SAMPLE_CTR:g} of the sampling step (usually an undertrained model; results.json says which).', '']
    return '\n'.join(lines)


def run(path, device=None):
    """Every step for the dataset YAML at `path` (module docstring). device: torch device for training and timing
    (default: the package's, a GPU if there is one). Returns the results (results.json content)."""
    from .inference import load_checkpoint, predict
    from .training import default_device

    cfg, events, models, pairs, configs = run_config(path)
    out = cfg['out']
    os.makedirs(out, exist_ok=True)
    device = device or default_device()
    state_path = os.path.join(out, 'run.json')
    state = read_json(state_path) if os.path.isfile(state_path) else {}

    def save():
        write_json(state, state_path)

    # 1. prepare
    stat = os.stat(cfg['data'])
    h_prep = digest([__version__, {k: v for k, v in cfg.items() if k != 'yaml'}, stat.st_size, stat.st_mtime])
    if state.get('prepare') != h_prep or not os.path.isfile(os.path.join(out, 'info.json')):
        print('== prepare', flush=True)
        P.summary(P.prepare(cfg, events))
        state = {'prepare': h_prep}
        save()
    else:
        print('== prepare: up to date', flush=True)
    info = read_json(os.path.join(out, 'info.json'))

    # 2. LED / CFD reference
    if state.get('reference') != h_prep or not os.path.isfile(os.path.join(out, 'reference.json')):
        print('== LED / CFD reference', flush=True)
        R.reference(out)
        state['reference'] = h_prep
        save()
    else:
        print('== LED / CFD reference: up to date', flush=True)
    ref = read_json(os.path.join(out, 'reference.json'))

    # 3. training, one model per detector, model type and pairs
    state.setdefault('models', {})
    checkpoints = {}
    for (m, p, d), c in configs.items():
        name = f'{m}_{p}_{d}'
        h = digest([h_prep, asdict(c)])
        ckpt = os.path.join(out, 'models', name)
        if state['models'].get(name) == h and os.path.isfile(ckpt + '.json'):
            print(f'== {name}: up to date', flush=True)
        else:
            print(f'== train {name}', flush=True)
            t0 = time.time()
            train_one(out, name, d, c, device)
            print(f'{name}: {time.time() - t0:.0f} s', flush=True)
            state['models'][name] = h
            save()
        checkpoints[m, p, d] = ckpt

    # 4. timing and the table: each pair's test coincidences, every model on its detector's timed channel
    models_loaded, settings = {}, {}
    for key, ckpt in checkpoints.items():
        models_loaded[key] = model = load_checkpoint(ckpt, device)
        meta = model[1]
        settings[key] = (f"{meta['epochs']} epochs, window {meta['before_samples']} + {meta['after_samples']} "
                         f"samples, delays to {meta['max_delay_ns']:.3g} ns")
    results = {}
    for pair, t in info['test'].items():
        a, b = t['detectors']
        x = np.load(os.path.join(out, t['file']))['data']
        rows = []
        for meth, r in ref['pairs'][pair].items():
            if meth in ('LED', 'CFD'):
                s = r['setting']
                setting = (f"level {100 * s['level']:g} %" if meth == 'LED' else
                           f"fraction {100 * s['fraction']:g} %, delay {s['delay_ns']:.3g} ns")
                rows.append(dict(method=meth, setting=setting, **{k: r[k] for k in
                                                                  ('ctr_held_out', 'err_held_out', 'ctr_all', 'err_all')}))
        for m, p in itertools.product(models, pairs):
            ta, tb = (predict(models_loaded[m, p, d], x[:, :, k], device=device, time_step=info['time_step'])
                      for d, k in zip((a, b), t['timed']))
            tof = ta - tb
            held, err_held = R.ctr(tof[1::2])
            full, err_full = R.ctr(tof)
            rows.append(dict(method=f'{m}, {p} pairs', setting='; '.join(f'{d}: {settings[m, p, d]}' for d in (a, b)),
                             ctr_held_out=held, err_held_out=err_held, ctr_all=full, err_all=err_full,
                             flag=suspicious_ctr(tof, full / 1000, info['time_step']) if np.isfinite(full) else None))
        results[pair] = dict(coincidences=len(x), methods=rows)
    write_json(results, os.path.join(out, 'results.json'))
    md = table(results, info['time_step'])
    with open(os.path.join(out, 'results.md'), 'w') as f:
        f.write(md + '\n')
    print('\n' + md)
    print(f"Saved {os.path.join(out, 'results.md')} and results.json")
    return results
