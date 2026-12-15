"""`mltiming train` and `mltiming infer` on an experiment file, after `mltiming prepare`:

    mltiming prepare experiment.yaml     # the data -> each detector's singles, each pair's validation and test coincidences
    mltiming train experiment.yaml       # one model per detector, on its own singles
    mltiming infer experiment.yaml       # the CTR table: LED, CFD and the network on each pair's test coincidences
    mltiming infer experiment.yaml --data new.npy     # time new data with the trained models

Models are saved in out/models/ as <model_type>_<pairs>_<detector>: changing model_type or pairs and training again
keeps the others; infer times the ones the file names.

With ctr_every in the file, train also times each pair's validation coincidences every ctr_every epochs and writes the
CTR against epoch of every detector pair: out/models/<model_type>_<pairs>_ctr_epochs.json and
figures/<model_type>_<pairs>_ctr_epochs.png (the knee), with LED and CFD on the same coincidences once infer has chosen
their settings. Choosing the epochs from it leaves the test set untouched. It needs two detectors or more.

infer writes, in `out`: reference.json and reference.png (the LED and CFD settings, chosen on the even-numbered test
coincidences), and, for the model type and pairs the file names, results_<model_type>_<pairs>.json and .md: for each
detector pair, the CTR of LED, CFD and the network on the held-out (odd-numbered) half of its test coincidences and on
all of them, and results_<model_type>_<pairs>.png: their held-out TOF histograms with the Gaussian fits. Each model's
results stay beside the others'. The LED and CFD reference is computed again at every infer, though it depends only on
the prepared data (about 5 min for 18,000 coincidences on a CPU): reusing reference.json is a possible improvement.
"""
import json
import os

import numpy as np

from . import prepare as P
from . import reference as R
from .analysis import SUB_SAMPLE_CTR, suspicious_ctr
from .config import load_experiment
from .data import open_events


def prepared(exp, cfg):
    """info.json of the prepared data; ValueError if there is none, or it was prepared with other settings than the
    file's (prepare.PREPARED_BY)."""
    path = os.path.join(exp['out'], 'info.json')
    yml = os.path.relpath(exp['yaml'])
    if not os.path.isfile(path):
        raise ValueError(f"{exp['out']}: no prepared data: run `mltiming prepare {yml}` first")
    with open(path) as f:
        info = json.load(f)
    now = P.recorded(P.dataset_settings(exp, cfg))
    differ = [k for k in now if info['settings'].get(k) != now[k]]
    if differ:
        what = ', '.join(f"{k} ({info['settings'].get(k)!r} there, {now[k]!r} now)" for k in differ)
        raise ValueError(f"the data in {exp['out']} were prepared with other settings: {what}. Run "
                         f'`mltiming prepare {yml}` again')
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
    if cfg.ctr_every is not None and 'val' not in info:
        raise ValueError(f"ctr_every: one detector ({', '.join(dets)}), no coincidences to time: leave ctr_every out")
    paths = []
    for d in dets:
        x, xv = (np.load(os.path.join(exp['out'], f'{d}_{s}.npz'))['data'] for s in ('train', 'val'))
        ckpt = checkpoint(exp, cfg, d)
        train_model(x, xv, cfg, name=os.path.basename(ckpt), output_dir=os.path.dirname(ckpt), detectors=[d],
                    device=device, ctr_pulses=validation(exp, info, d) if cfg.ctr_every else None)
        paths.append(ckpt)
    if cfg.ctr_every is not None:
        ctr_curves(exp, cfg, info)
    return paths


def validation(exp, info, detector):
    """{pair: the detector's pulses in the validation coincidences of that pair}."""
    return {pair: R.coincidences(exp['out'], v)[:, :, v['detectors'].index(detector)]
            for pair, v in info['val'].items() if detector in v['detectors']}


def ctr_curves(exp, cfg, info):
    """CTR against epoch of every detector pair on its validation coincidences, from the timestamps train saved, and,
    if infer has chosen the LED and CFD settings (reference.json), their CTR on the same coincidences. Writes
    models/<model>_ctr_epochs.json and figures/<model>_ctr_epochs.png; returns {pair: {epochs, ctr, err}}."""
    name = f'{cfg.model_type}_{cfg.pairs}'
    times = {d: np.load(checkpoint(exp, cfg, d) + '_ctr_times.npz') for d in info['detectors']}
    curves = {}
    for pair, v in info['val'].items():
        a, b = v['detectors']
        epochs = np.intersect1d(times[a]['epochs'], times[b]['epochs'])
        ia, ib = (np.searchsorted(times[d]['epochs'], epochs) for d in (a, b))
        c = [R.ctr(times[a][pair][i] - times[b][pair][j]) for i, j in zip(ia, ib)]
        curves[pair] = dict(epochs=epochs.tolist(), ctr=[v[0] for v in c], err=[v[1] for v in c])
        ok = np.isfinite(curves[pair]['ctr'])
        if ok.any():
            k = int(np.nanargmin(curves[pair]['ctr']))
            print(f"{pair}: CTR (validation coincidences) {curves[pair]['ctr'][-1]:.1f} ps at the last epoch, lowest "
                  f"{curves[pair]['ctr'][k]:.1f} ps at epoch {epochs[k]}")
    models = os.path.join(exp['out'], 'models')
    with open(os.path.join(models, f'{name}_ctr_epochs.json'), 'w') as f:
        json.dump(curves, f, indent=1, default=float)
    ref_path = os.path.join(exp['out'], 'reference.json')
    ref = {}
    if os.path.isfile(ref_path):
        settings = json.load(open(ref_path))['pairs']
        ref = {pair: R.ctr_at(R.coincidences(exp['out'], v), info['time_step'], settings[pair])
               for pair, v in info['val'].items() if pair in settings}
    plot_ctr_curves(curves, ref, f'{cfg.model_type}, {cfg.pairs} pairs',
                    os.path.join(models, 'figures', f'{name}_ctr_epochs.png'))
    print(f"Saved {os.path.join(models, name + '_ctr_epochs.json')} and figures/{name}_ctr_epochs.png")
    return curves


def plot_ctr_curves(curves, ref, label, path):
    """CTR against epoch, one panel per pair, with LED and CFD (ref: {pair: {method: (CTR, error)}}) where given."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7, 4 * len(curves)))
    for ax, (pair, c) in zip(np.atleast_1d(fig.subplots(len(curves), 1, squeeze=False)[:, 0]), curves.items()):
        ax.errorbar(c['epochs'], c['ctr'], c['err'], fmt='.-', ms=3, lw=1, label=label)
        for m, color in (('LED', 'gray'), ('CFD', 'black')):
            if pair in ref and np.isfinite(ref[pair][m][0]):
                ax.axhline(ref[pair][m][0], color=color, ls='--', lw=1, label=f'{m} (settings chosen by infer)')
        ax.set(xlabel='Epoch', ylabel='CTR (ps), validation coincidences', title=pair)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110)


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
    """The results table (results_<model_type>_<pairs>.md): one table per detector pair."""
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
                  f'{SUB_SAMPLE_CTR:g} of the sampling step (usually an undertrained model; the .json beside this file says which).', '']
    return '\n'.join(lines)


def plot_results(tofs, path):
    """The held-out TOF histogram of every method with its Gaussian fit (the CTR in the legend): one row per detector
    pair, one panel per method, on a common time axis. tofs: {pair: {method: TOF of every test coincidence (ns)}}."""
    import matplotlib.pyplot as plt

    from .analysis import plot_coincidence
    n = max(len(m) for m in tofs.values())
    fig, axes = plt.subplots(len(tofs), n, figsize=(4.5 * n, 3.8 * len(tofs)), squeeze=False, sharex=True)
    for row, (pair, methods) in zip(axes, tofs.items()):
        for k, (ax, (m, tof)) in enumerate(zip(row, methods.items())):
            plt.sca(ax)
            try:
                plot_coincidence(tof[1::2], label=m, color=f'C{k}')
            except RuntimeError:                      # no CTR (R.ctr): no fit to draw
                ax.plot([], [], ' ', label=f'{m}: no CTR')
            ax.legend(fontsize=8, loc='upper left')
            ax.set(title=f'{pair}, held-out half', xlabel=r'$\Delta t$ - offset (ns)', ylabel='Counts')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def trained(meta):
    """How long a checkpoint was trained: 'N epochs', or with patience the epoch kept (lowest validation loss)."""
    if meta.get('patience') is None:
        return f"{meta['epochs']} epochs"
    return f"epoch {meta['saved_epoch']} of {meta['epochs']} (lowest val loss, patience {meta['patience']})"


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
    ref, tofs = R.reference(exp['out'])
    method = f'{cfg.model_type}, {cfg.pairs} pairs'
    settings = {d: f"{trained(m[1])}, window {m[1]['before_samples']} + {m[1]['after_samples']} samples, "
                   f"delays to {m[1]['max_delay_ns']:.3g} ns" for d, m in models.items()}
    results = {}
    for pair, t in info['test'].items():
        a, b = t['detectors']
        x = R.coincidences(exp['out'], t)
        rows = []
        for meth in ('LED', 'CFD'):
            r = ref['pairs'][pair][meth]
            s = r['setting']
            setting = (f"level {100 * s['level']:g} %" if meth == 'LED' else
                       f"fraction {100 * s['fraction']:g} %, delay {s['delay_ns']:.3g} ns")
            rows.append(dict(method=meth, setting=setting,
                             **{k: r[k] for k in ('ctr_held_out', 'err_held_out', 'ctr_all', 'err_all')}))
        ta, tb = (predict(models[d], x[:, :, k], device=device, time_step=info['time_step'])
                  for k, d in enumerate((a, b)))
        tof = ta - tb
        tofs[pair][method] = tof
        held, err_held = R.ctr(tof[1::2])
        full, err_full = R.ctr(tof)
        rows.append(dict(method=method, setting='; '.join(f'{d}: {settings[d]}' for d in (a, b)),
                         ctr_held_out=held, err_held_out=err_held, ctr_all=full, err_all=err_full,
                         flag=suspicious_ctr(tof, full / 1000, info['time_step']) if np.isfinite(full) else None))
        results[pair] = dict(coincidences=len(x), methods=rows)
    stem = os.path.join(exp['out'], f'results_{cfg.model_type}_{cfg.pairs}')
    with open(stem + '.json', 'w') as f:
        json.dump(results, f, indent=1, default=float)
    md = table(results)
    with open(stem + '.md', 'w') as f:
        f.write(md + '\n')
    print('\n' + md)
    plot_results(tofs, stem + '.png')
    print(f'Saved {stem}.md, .json and .png')
    return results


def infer_new(exp, cfg, info, data, output, device):
    """Timestamps of every detector on new raw events `data` (as the file's `data`: positive, baseline-subtracted;
    no energy gate), and the CTR of every pair. Saves the timestamps to `output` (.npz, one array per detector) if
    given. Returns {detector: timestamps (ns)}."""
    from .inference import predict
    from .preprocessing import normalize_by_max
    dets = info['detectors']
    x = open_events(data)
    P.check_input(x, sorted(set(dets.values())), cfg.time_step, cfg.threshold, cfg.baseline_samples)
    models = load_models(exp, cfg, dets, device)
    times = {d: predict(models[d], normalize_by_max(np.asarray(x[:, :, ch], np.float32)), device=device,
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
