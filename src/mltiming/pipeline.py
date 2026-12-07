"""One command from a dataset YAML to the CTR table: prepare, LED / CFD reference, training, timing.

    mltiming run dataset.yaml

The dataset YAML is `mltiming prepare`'s (data, out, time_step, detectors, gates, ...; mltiming.prepare)
plus what to train, all optional:
  models   model types, one or more of CNN, MLPWAVE, MLP, KAN (default [CNN]); [] trains nothing (reference only)
  pairs    training pairs, one or more of virtual, real (detectors given as [timed, copy]) or any pair generator
           registered with mltiming.pairs.register_pairs (default [virtual])
  train    any other training setting (configs/default.yaml: epochs, learning_rate, seed, copy_delay_ns for real
           pairs, ...); the time step and the threshold are the dataset's
Every model x pairs combination is trained once per detector on its own training singles and timed on the test
coincidences: `models: [CNN]` with the default pairs trains one CNN per detector.

  models: [CNN, MLP]
  pairs: [virtual, real]
  train: {epochs: 500}

Each step is skipped when its output exists and was made from the same settings and package version (out/run.json):
adding a model to the list trains only that one, and changing a dataset setting reruns everything after it.

Output in `out`: prepare's and reference's files, models/ (checkpoints and training figures), results.json and
results.md: the CTR of LED, CFD and every model on the held-out half of the coincidences (the reference's settings
are chosen on the other half) and on all of them.
"""
import hashlib
import itertools
import json
import os
import time
from dataclasses import asdict, replace

import numpy as np

from . import __version__
from . import prepare as P
from . import reference as R
from .config import load_config
from .models import MODEL_TYPES
from .pairs import pair_type

FROM_THE_DATASET = ('time_step', 'threshold', 'model_type', 'pairs')   # not in `train`: set by the dataset and the lists
SUB_SAMPLE_CTR = 0.1     # a CTR below this fraction of the time step is flagged: times locked to the sampling grid


def as_list(v, default):
    return list(default) if v is None else [v] if isinstance(v, str) else list(v)


def digest(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run_config(path):
    """(dataset cfg, events, models, pairs, training Config per (model, pairs, detector)) of a dataset YAML."""
    cfg, events = P.load_dataset(path)
    models = as_list(cfg.pop('models', None), ['CNN'])
    pairs = as_list(cfg.pop('pairs', None), ['virtual'])
    train = dict(cfg.pop('train', None) or {})
    bad = [m for m in models if m not in MODEL_TYPES]
    if bad:
        raise ValueError(f'{path}: unknown model type(s) {bad} (models: {", ".join(MODEL_TYPES)})')
    for p in pairs:
        pair_type(p)
    if set(train) & set(FROM_THE_DATASET):
        raise ValueError(f'{path}: {sorted(set(train) & set(FROM_THE_DATASET))} in `train`: the time step and the '
                         'threshold are the dataset\'s, the model types and pairs the `models` and `pairs` lists')
    dets = cfg['detectors']
    two = [p for p in pairs if pair_type(p).records == 2]
    if two and not all(isinstance(c, list) for c in dets.values()):
        raise ValueError(f'{path}: {two} pairs need every detector as [timed, copy] channels')
    delays = train.pop('copy_delay_ns', None)
    if 'real' in pairs:
        if delays is None:
            raise ValueError(f'{path}: real pairs need train: {{copy_delay_ns: ...}}, the delay of each copy after its '
                             'timed channel (ns), one value or one per detector')
        delays = list(delays) if isinstance(delays, (list, tuple)) else [delays] * len(dets)
        if len(delays) != len(dets):
            raise ValueError(f'{path}: copy_delay_ns has {len(delays)} values for {len(dets)} detectors')
    configs = {}
    for m, p in itertools.product(models, pairs):
        base = load_config(None, **train, time_step=cfg['time_step'], threshold=cfg['threshold'], model_type=m, pairs=p)
        for k, d in enumerate(dets):
            configs[m, p, d] = replace(base, copy_delay_ns=delays[k]) if p == 'real' else base
    return cfg, events, models, pairs, configs


def train_one(out, name, d, c, device):
    """Train detector d's model `name` with config c on its prepared singles; returns the checkpoint path."""
    from .training import train_model
    x = np.load(os.path.join(out, f'{d}_train.npz'))['data']
    xv = np.load(os.path.join(out, f'{d}_val.npz'))['data']
    if pair_type(c.pairs).records == 1 and x.ndim == 3:     # real-pair layout, trained on the timed channel alone
        x, xv = x[:, :, 0], xv[:, :, 0]
    models_dir = os.path.join(out, 'models')
    train_model(x, xv, c, name=name, output_dir=models_dir, figures_dir=os.path.join(models_dir, 'figures'),
                detectors=[d], device=device)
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
            if np.isfinite(r['ctr_all']) and r['ctr_all'] < 1000 * SUB_SAMPLE_CTR * time_step:
                mark, flagged = ' *', True
            lines.append(f"| {r['method']} | {r['setting']} | {fmt(r['ctr_held_out'], r['err_held_out'])} | "
                         f"{fmt(r['ctr_all'], r['err_all'])}{mark} |")
        lines.append('')
    if flagged:
        lines += [f'\\* Below {SUB_SAMPLE_CTR:g} of the sampling step: usually times locked to the sampling grid (e.g. '
                  'an undertrained model), not a real resolution.', '']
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
    state = json.load(open(state_path)) if os.path.isfile(state_path) else {}

    def save():
        json.dump(state, open(state_path, 'w'), indent=1)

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
    info = json.load(open(os.path.join(out, 'info.json')))
    if 'test' not in info:
        raise ValueError(f'{out}: one detector, no coincidences to time')

    # 2. LED / CFD reference
    if state.get('reference') != h_prep or not os.path.isfile(os.path.join(out, 'reference.json')):
        print('== LED / CFD reference', flush=True)
        R.reference(out)
        state['reference'] = h_prep
        save()
    else:
        print('== LED / CFD reference: up to date', flush=True)
    ref = json.load(open(os.path.join(out, 'reference.json')))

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

    # 4. timing and the table
    x = np.load(os.path.join(out, 'test.npz'))['data']
    chs = info['test']['channels']
    timed = {d: chs.index(c) for d, c in ref['timed_channels'].items()}
    results = {}
    for a, b in itertools.combinations(timed, 2):
        pair = f'{a} - {b}'
        rows = []
        for meth, r in ref['pairs'][pair].items():
            if meth in ('LED', 'CFD'):
                s = r['setting']
                setting = (f"level {100 * s['level']:g} %" if meth == 'LED' else
                           f"fraction {100 * s['fraction']:g} %, delay {s['delay_ns']:.3g} ns")
                rows.append(dict(method=meth, setting=setting, **{k: r[k] for k in
                                                                  ('ctr_held_out', 'err_held_out', 'ctr_all', 'err_all')}))
        for m, p in itertools.product(models, pairs):
            t = {}
            for d in (a, b):
                model = load_checkpoint(checkpoints[m, p, d], device)
                t[d] = predict(model, x[:, :, timed[d]], device=device, time_step=info['time_step'])
                meta = model[1]
            tof = t[a] - t[b]
            held, err_held = R.ctr(tof[1::2])
            full, err_full = R.ctr(tof)
            rows.append(dict(method=f'{m}, {p} pairs',
                             setting=f"{meta['epochs']} epochs, window {meta['before_samples']} + "
                                     f"{meta['after_samples']} samples, delays to {meta['max_delay_ns']:.3g} ns",
                             ctr_held_out=held, err_held_out=err_held, ctr_all=full, err_all=err_full))
        results[pair] = dict(coincidences=len(x), methods=rows)
    json.dump(results, open(os.path.join(out, 'results.json'), 'w'), indent=1, default=float)
    md = table(results, info['time_step'])
    open(os.path.join(out, 'results.md'), 'w').write(md + '\n')
    print('\n' + md)
    print(f"Saved {os.path.join(out, 'results.md')} and results.json")
    return results
