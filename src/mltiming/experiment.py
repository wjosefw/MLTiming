"""`mltiming train` and `mltiming infer` on an experiment file, after `mltiming prepare`:

    mltiming prepare experiment.yaml     # the data -> each detector's training singles, each pair's test coincidences
    mltiming train experiment.yaml       # one model per detector, on its own singles
    mltiming infer experiment.yaml       # the CTR table: LED, CFD and the network on each pair's test coincidences
    mltiming infer experiment.yaml --data new.npy     # time new data with the trained models

Models are saved in out/models/ as <model_type>_<pairs>_<detector>: changing model_type or pairs and training again
keeps the others; infer times the ones the file names.

infer writes, in `out`: reference.json and reference.png (the LED and CFD settings, chosen on the even-numbered test
coincidences), results.json and results.md: for each detector pair, the CTR of LED, CFD and the network on the
held-out (odd-numbered) half of its test coincidences and on all of them.
"""
import json
import os

import numpy as np

from . import prepare as P
from . import reference as R
from .analysis import SUB_SAMPLE_CTR, suspicious_ctr
from .config import for_detectors, load_experiment
from .data import same_time_step
from .pairs import pair_type


def prepared(exp, cfg):
    """info.json of the prepared data; ValueError if there is none, or its time step is not the file's."""
    path = os.path.join(exp['out'], 'info.json')
    if not os.path.isfile(path):
        raise ValueError(f"{exp['out']}: no prepared data: run `mltiming prepare {os.path.relpath(exp['yaml'])}` first")
    with open(path) as f:
        info = json.load(f)
    if not same_time_step(info['time_step'], cfg.time_step):
        raise ValueError(f"the data in {exp['out']} were prepared at {info['time_step']:g} ns, the file says "
                         f'time_step {cfg.time_step:g}: run `mltiming prepare` again')
    return info


def checkpoint(exp, cfg, detector):
    return os.path.join(exp['out'], 'models', f'{cfg.model_type}_{cfg.pairs}_{detector}')


def train(path, device=None):
    """`mltiming train`: one model per detector of the experiment file at `path`, on its prepared singles. Returns the
    checkpoint paths."""
    from .training import train_model
    exp, cfg = load_experiment(path)
    info = prepared(exp, cfg)
    dets = info['detectors']
    records = pair_type(cfg.pairs).records
    if records > 1 and not all(isinstance(c, list) for c in dets.values()):
        raise ValueError(f'{path}: {cfg.pairs} pairs need every detector as [timed, copy] channels (detectors)')
    paths = []
    for d, c in zip(dets, for_detectors(cfg, len(dets))):
        x, xv = (np.load(os.path.join(exp['out'], f'{d}_{s}.npz'))['data'] for s in ('train', 'val'))
        if records == 1 and x.ndim == 3:              # [timed, copy] detectors, trained on the timed channel alone
            x, xv = x[:, :, 0], xv[:, :, 0]
        ckpt = checkpoint(exp, cfg, d)
        train_model(x, xv, c, name=os.path.basename(ckpt), output_dir=os.path.dirname(ckpt), detectors=[d],
                    device=device)
        paths.append(ckpt)
    return paths


def load_models(exp, cfg, dets, device):
    from .inference import load_checkpoint
    models = {}
    for d in dets:
        ckpt = checkpoint(exp, cfg, d)
        if not os.path.isfile(ckpt + '.json'):
            raise ValueError(f'{ckpt}: no trained model: run `mltiming train {os.path.relpath(exp["yaml"])}` first')
        models[d] = load_checkpoint(ckpt, device)
    return models


def fmt(v, e):
    return '—' if not np.isfinite(v) else f'{v:.1f} ± {e:.1f}'


def table(results):
    """results.md: one table per detector pair."""
    lines = ['# CTR (ps, FWHM)', '',
             'Held-out half: the odd-numbered coincidences (LED and CFD settings chosen on the even ones). All events: '
             'every coincidence.', '']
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


def infer(path, data=None, output=None, device=None):
    """`mltiming infer`: the CTR table of the experiment file at `path` (module docstring), or, with `data`, the
    timestamps of new data. Returns the results."""
    from .inference import predict
    from .training import default_device
    exp, cfg = load_experiment(path)
    info = prepared(exp, cfg)
    device = device or default_device()
    if data is not None:
        return infer_new(exp, cfg, info, data, output, device)
    if 'test' not in info:
        raise ValueError(f"{exp['out']}: one detector, no coincidences to time")
    models = load_models(exp, cfg, info['detectors'], device)
    ref = R.reference(exp['out'])
    method = f'{cfg.model_type}, {cfg.pairs} pairs'
    settings = {d: f"{m[1]['epochs']} epochs, window {m[1]['before_samples']} + {m[1]['after_samples']} samples, "
                   f"delays to {m[1]['max_delay_ns']:.3g} ns" for d, m in models.items()}
    results = {}
    for pair, t in info['test'].items():
        a, b = t['detectors']
        x = np.load(os.path.join(exp['out'], t['file']))['data']
        rows = []
        for meth in ('LED', 'CFD'):
            r = ref['pairs'][pair][meth]
            s = r['setting']
            setting = (f"level {100 * s['level']:g} %" if meth == 'LED' else
                       f"fraction {100 * s['fraction']:g} %, delay {s['delay_ns']:.3g} ns")
            rows.append(dict(method=meth, setting=setting,
                             **{k: r[k] for k in ('ctr_held_out', 'err_held_out', 'ctr_all', 'err_all')}))
        ta, tb = (predict(models[d], x[:, :, k], device=device, time_step=info['time_step'])
                  for d, k in zip((a, b), t['timed']))
        tof = ta - tb
        held, err_held = R.ctr(tof[1::2])
        full, err_full = R.ctr(tof)
        rows.append(dict(method=method, setting='; '.join(f'{d}: {settings[d]}' for d in (a, b)),
                         ctr_held_out=held, err_held_out=err_held, ctr_all=full, err_all=err_full,
                         flag=suspicious_ctr(tof, full / 1000, info['time_step']) if np.isfinite(full) else None))
        results[pair] = dict(coincidences=len(x), methods=rows)
    with open(os.path.join(exp['out'], 'results.json'), 'w') as f:
        json.dump(results, f, indent=1, default=float)
    md = table(results)
    with open(os.path.join(exp['out'], 'results.md'), 'w') as f:
        f.write(md + '\n')
    print('\n' + md)
    print(f"Saved {os.path.join(exp['out'], 'results.md')} and results.json")
    return results


def infer_new(exp, cfg, info, data, output, device):
    """Timestamps of every detector on new raw events `data` (as the file's `data`: positive, baseline-subtracted;
    no energy gate), and the CTR of every pair. Saves the timestamps to `output` (.npz, one array per detector) if
    given. Returns {detector: timestamps (ns)}."""
    from .inference import predict
    from .preprocessing import normalize_by_max
    dets = info['detectors']
    x = P.open_events(data)
    P.check_input(x, sorted({c for ch in dets.values() for c in P.channels(ch)}), baseline_samples=cfg.baseline_samples)
    models = load_models(exp, cfg, dets, device)
    times = {d: predict(models[d], normalize_by_max(np.asarray(x[:, :, P.timed(ch)], np.float32)), device=device,
                        time_step=cfg.time_step) for d, ch in dets.items()}
    print(f'{data}: {len(x)} events')
    for pair in info.get('test', {}).values():
        a, b = pair['detectors']
        tof = times[a] - times[b]
        c, e = R.ctr(tof)
        print(f'{a} - {b}: CTR {c:.1f} +/- {e:.1f} ps ({np.isfinite(tof).sum()} events with both timestamps)')
    if output:
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        np.savez(output, **times)
        print('Saved', output)
    return times
