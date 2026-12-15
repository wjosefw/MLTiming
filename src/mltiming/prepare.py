"""Prepare the data of an experiment file: raw multi-channel waveforms in, the files `mltiming train` and
`mltiming infer` read out. No code per dataset.

    mltiming prepare experiment.yaml

Steps:
  1. events    an (N, M, C) array of events x samples x channels: .npy (memory-mapped) or .npz (key 'data'), with
               positive, baseline-subtracted pulses (ValueError if a detector's channel looks negative, or its baseline
               is not at zero within 3 noise sd: flip the sign and subtract the baseline first).
  2. energy    the trapezoidal area of the whole record, in data units x samples (not x ns): the units of `gate`
               and `photopeak_search`, and of energy.png.
  3. gate      per detector [lo, hi] in that energy, from the YAML; else measured: the 511 keV photopeak, fitted as a
               Gaussian on a linear background, and the gate is its mean +- gate_fwhm x FWHM / 2 (default 1 FWHM wide).
  4. splits    of the coincidences (events with two detectors or more in their gates), in time order: the first
               n_train are the training events, the next n_val the validation events, the rest the test events. A
               detector's training and validation singles are its pulses in those events where it is in its gate
               (with two detectors, every one); a pair's validation and test coincidences are the validation and test
               events with both in their gates. Events with one detector alone in its gate are not used (with one
               detector: its training and validation are the first events in its gate, and there is no test set).
  5. pulses    normalised by mltiming's normalize_by_max; pulses with no crossing of `threshold`
               (mltiming's crop reference) are dropped.

info.json also records the settings the prepared data depend on (PREPARED_BY): `mltiming train` and `infer` refuse
an experiment file that has changed them since.

Output (`out:`): {detector}_train.npz, {detector}_val.npz (N, M), val_{a}_{b}.npz and test_{a}_{b}.npz per detector
pair (N, M, 2) with the two detectors' channels (a's, then b's), each with its `time_step`, energy.png
(spectra, photopeak fits, gates) and info.json (every setting as used, the photopeaks, the counts).

Its keys of the experiment file (`data`, `out`, `time_step`, `pairs` and `detectors` are required; the training
settings are mltiming.config's):
  data, out, time_step (ns), pairs (how training pairs are made; prepare does not depend on it)
  detectors           {name: channel}; channels from 0
  gate                {name: [lo, hi]} (default: measured)
  gate_fwhm           measured gate width in photopeak FWHM (default 1.0)
  photopeak_search    {name: [lo, hi]}: where to look for the photopeak (default: the highest-energy clear peak)
  n_events, n_train, n_val   (default: all, 15000, 5000)
  threshold           0.1 (pulses that never cross it are dropped; also the training crop's reference)
  baseline_samples    samples of baseline at the start of each record (default: found from the pulses; set it for a
                      short pre-trigger); also the training's
"""
import itertools
import json
import os

import numpy as np

from .config import load_experiment
from .data import detector_channels, open_events
from .preprocessing import check_baselines, normalize_by_max, threshold_crossing

GATE_FWHM = 1.0                   # measured gate width in photopeak FWHM (the past follow-up datasets: 1)
SPECTRUM_BINS = 400               # energy histogram bins
CHUNK = 20000                     # events per block


# ----------------------------------------------------------------------------------------------------------------------
# Energy and photopeak
# ----------------------------------------------------------------------------------------------------------------------
def energies(x):
    """Pulse areas (n, C) of events x (n, M, C): the trapezoidal integral (float64, data units x samples) of the whole
    record; float32."""
    z = np.asarray(x, np.float64)
    return ((z[:, 1:] + z[:, :-1]) / 2).sum(1).astype(np.float32)


def spectrum_range(e):
    """The energy histogram range: 0 to 1.1 times the 99.9th percentile."""
    e = np.asarray(e, np.float64)
    e = e[np.isfinite(e)]
    return (0.0, float(np.percentile(e, 99.9)) * 1.1) if len(e) else (0.0, 1.0)


def _histogram(e, bins, erange):
    e = np.asarray(e, np.float64)
    e = e[np.isfinite(e)]
    h, edges = np.histogram(e, bins, erange or spectrum_range(e))
    return 0.5 * (edges[1:] + edges[:-1]), h


def photopeak(e, window, bins=SPECTRUM_BINS, erange=None):
    """One fit of a Gaussian on a linear background to the spectrum's bins in window (lo, hi) widened by half its width on each side. Returns dict(mean, sigma, amplitude, c, b, lo, hi); ValueError
    when the range holds fewer than 7 bins or the fit finds no peak in the window."""
    from scipy.optimize import curve_fit
    x, h = _histogram(e, bins, erange)
    g0, g1 = window
    lo, hi = g0 - (g1 - g0) / 2, g1 + (g1 - g0) / 2
    sel = (x >= lo) & (x <= hi)
    if not sel.any():
        raise ValueError(f'{g0:.4g}..{g1:.4g} is outside the histogram ({x[0]:.4g}..{x[-1]:.4g})')
    if sel.sum() < 7:
        raise ValueError(f'only {int(sel.sum())} bins in {lo:.4g}..{hi:.4g}; use more bins')
    xs, hw = x[sel], h[sel].astype(np.float64)
    inside = (xs >= g0) & (xs <= g1)
    k = int(np.flatnonzero(inside)[np.argmax(hw[inside])]) if inside.any() else int(np.argmax(hw))
    x0 = 0.5 * (lo + hi)

    def f(v, A, m, s, C, B):
        return A * np.exp(-0.5 * ((v - m) / s) ** 2) + C + B * (v - x0)
    p0 = [hw[k] - hw.min(), xs[k], (g1 - g0) / 4, hw.min(), 0.0]
    try:
        p, _ = curve_fit(f, xs, hw, p0, maxfev=10000)
    except RuntimeError:
        raise ValueError(f'no Gaussian fit in {lo:.4g}..{hi:.4g}') from None
    A, m, sg, C, B = map(float, p)
    if not (A > 0 and g0 < m < g1 and abs(sg) < g1 - g0):
        raise ValueError(f'no peak in {g0:.4g}..{g1:.4g}')
    return dict(mean=m, sigma=abs(sg), amplitude=A, c=C - B * x0, b=B, lo=float(lo), hi=float(hi))


def peak_window(e, bins=200, min_frac=0.2):
    """Where to fit the photopeak when nothing says: the FWHM edges of the highest-energy peak of the smoothed
    spectrum that holds at least min_frac of its tallest bin (for 22Na, the 511 keV peak; 1275 keV is far smaller)."""
    h, b = np.histogram(e, bins, range=(0, np.percentile(e, 99.5)))
    h = np.convolve(h, np.ones(5) / 5, 'same')
    peaks = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] >= min_frac * h.max()]
    if not peaks:
        raise ValueError('no clear peak in the spectrum: set photopeak_search or gate')
    p = lo = hi = peaks[-1]
    while lo > 0 and h[lo] > h[p] / 2:
        lo -= 1
    while hi < len(h) - 1 and h[hi] > h[p] / 2:
        hi += 1
    return float(b[lo]), float(b[hi + 1])


def measured_gate(e, search=None, gate_fwhm=GATE_FWHM):
    """The photopeak of spectrum e (fitted in `search`, or in peak_window) and the gate mean +- gate_fwhm FWHM / 2."""
    p = photopeak(e, search or peak_window(e))
    half = gate_fwhm * 2.35482 * p['sigma'] / 2
    return (p['mean'] - half, p['mean'] + half), p


# ----------------------------------------------------------------------------------------------------------------------
# Dataset description
# ----------------------------------------------------------------------------------------------------------------------
PREPARED_BY = ('data', 'time_step', 'detectors', 'n_events', 'gate', 'gate_fwhm', 'photopeak_search', 'n_train', 'n_val',
               'threshold')       # the settings the prepared data depend on: info.json records them


def dataset_settings(exp, train):
    """The dataset keys of a load_experiment'ed file (exp), completed with the defaults (module docstring), with the
    time step, threshold and baseline_samples of its training settings (train, a Config)."""
    cfg = dict(exp, time_step=train.time_step, threshold=train.threshold, baseline_samples=train.baseline_samples)
    for k, v in (('gate_fwhm', GATE_FWHM), ('n_train', 15000), ('n_val', 5000)):
        cfg.setdefault(k, v)
    return cfg


def recorded(cfg):
    """The PREPARED_BY settings of a dataset_settings cfg, as info.json holds them."""
    return json.loads(json.dumps({k: cfg.get(k) for k in PREPARED_BY}))


def load_dataset(path):
    """The dataset settings of the experiment file at `path` (dataset_settings), checked against the data. Returns
    (cfg, events)."""
    cfg = dataset_settings(*load_experiment(path))
    x = open_events(cfg['data'])
    nch = x.shape[2]
    cfg['detectors'] = detector_channels(cfg['detectors'], nch, f"{cfg['data']}: ")     # the channels exist
    for key in ('gate', 'photopeak_search'):
        v = cfg.get(key)
        if v is not None and not isinstance(v, dict):
            raise ValueError(f'{path}: `{key}` is {{detector: [lo, hi]}} (leave it out to measure it)')
        unknown = sorted(set(map(str, v or {})) - set(cfg['detectors']))
        if unknown:
            raise ValueError(f"{path}: `{key}` names {', '.join(unknown)}, not detectors (they are "
                             f"{', '.join(cfg['detectors'])})")
        if v:
            cfg[key] = {str(k): x for k, x in v.items()}
    return cfg, x


# ----------------------------------------------------------------------------------------------------------------------
# Preparation
# ----------------------------------------------------------------------------------------------------------------------
def check_input(x, chans, time_step, threshold, baseline_samples=None, n=2000):
    """ValueError unless the channels `chans` of events x hold positive, baseline-subtracted pulses (over the first n
    events: the median maximum above minus the median minimum, and, max-normalised, the baseline at zero by
    preprocessing.check_baselines, as training checks it)."""
    missing = [c for c in chans if not 0 <= c < x.shape[2]]
    if missing:
        raise ValueError(f"channel{'s' * (len(missing) > 1)} {', '.join(map(str, missing))} of the detectors: the data "
                         f'have {x.shape[2]} channel{"s" * (x.shape[2] > 1)} (from 0)')
    first = np.asarray(x[:n], np.float64)
    for c in chans:
        p = first[:, :, c]
        peak, low = np.median(p.max(1)), np.median(p.min(1))
        if -low > peak:
            raise ValueError(f'channel {c}: the pulses look negative (median minimum {low:.4g}, maximum {peak:.4g}): '
                             'MLTiming expects positive pulses. Flip their sign first.')
        check_baselines(normalize_by_max(p), time_step, threshold, baseline_samples, f'channel {c}')


def prepare(cfg, x, figure=True):
    """Prepare the dataset of a load_dataset'ed cfg from its events x. Writes cfg['out'] (module docstring) and returns
    the info dict."""
    out = cfg['out']
    os.makedirs(out, exist_ok=True)
    if cfg.get('n_events'):
        x = x[:cfg['n_events']]
    n = len(x)
    dets = cfg['detectors']
    check_input(x, sorted(set(dets.values())), cfg['time_step'], cfg['threshold'], cfg.get('baseline_samples'))

    # Energies, in blocks
    chans = list(dets.values())
    E = np.concatenate([energies(np.asarray(x[i:i + CHUNK][:, :, chans]))
                        for i in range(0, n, CHUNK)])
    E = {d: E[:, k] for k, d in enumerate(dets)}

    # Gates
    gates, peaks = {}, {}
    given = cfg.get('gate') or {}
    for d in dets:
        if d in given:
            gates[d] = tuple(map(float, given[d]))
            try:
                peaks[d] = photopeak(E[d], gates[d])
            except ValueError as e:
                peaks[d] = None
                print(f'{d}: no photopeak fit in the gate ({e})')
        else:
            gates[d], peaks[d] = measured_gate(E[d], (cfg.get('photopeak_search') or {}).get(d), cfg['gate_fwhm'])
    ing = {d: (E[d] > gates[d][0]) & (E[d] < gates[d][1]) for d in dets}

    def load(idx, chs):
        """Max-normalised pulses (n, M, len(chs)); those every channel times."""
        p = normalize_by_max(np.asarray(x[idx][:, :, chs], np.float32))
        ok = np.all([np.isfinite(threshold_crossing(p[:, :, k], cfg['threshold'])) for k in range(len(chs))], axis=0)
        return p[ok], int((~ok).sum())

    info = dict(settings=recorded(cfg), data=cfg['data'], events=n, samples=int(x.shape[1]), time_step=cfg['time_step'],
                detectors=dets,
                gate={d: list(g) for d, g in gates.items()},
                gate_source={d: 'given' if d in given else
                             f"measured: photopeak +- {cfg['gate_fwhm']:g} FWHM / 2" for d in dets},
                photopeak={d: (None if p is None else dict(mean=p['mean'], sigma=p['sigma'],
                                                             resolution_fwhm=2.35482 * p['sigma'] / p['mean']))
                           for d, p in peaks.items()},
                in_gate={d: int(ing[d].sum()) for d in dets})
    def save(path, pulses):
        np.savez(path, data=pulses.astype(np.float32), time_step=cfg['time_step'])

    # Splits, of the events: the coincidences (events with two detectors or more in their gates; with one detector,
    # the events in its gate), in time order: the first n_train are for training, the next n_val for validation, the
    # rest the test set. A detector's training and validation singles are its pulses in those events where it is in its
    # gate; a pair's validation and test coincidences, the validation and test events with both in their gates.
    pairs = list(itertools.combinations(dets, 2))
    nt, nv = cfg['n_train'], cfg['n_val']
    coinc = np.flatnonzero(sum(ing[d].astype(int) for d in dets) >= (2 if pairs else 1))
    if len(coinc) < nt + nv + bool(pairs):
        what = 'coincidences (events with two detectors in their gates)' if pairs else 'events in the gate'
        raise ValueError(f'{len(coinc)} {what} for n_train + n_val = {nt + nv}{" and a test set" if pairs else ""}: '
                         'lower n_train and n_val, or use more events.')
    split = {'train': coinc[:nt], 'val': coinc[nt:nt + nv], 'test': coinc[nt + nv:]}
    for d, ch in dets.items():
        info[d] = dict(dropped_no_crossing=0)
        for s in ('train', 'val'):
            p, dropped = load(split[s][ing[d][split[s]]], [ch])
            if len(p) == 0:
                raise ValueError(f'{d}: no {SPLIT_NAMES[s]} singles (no {SPLIT_NAMES[s]} event with {d} in its gate): '
                                 'raise n_train and n_val, or use more events.')
            save(os.path.join(out, f'{d}_{s}.npz'), p[:, :, 0])
            info[d][s] = len(p)
            info[d]['dropped_no_crossing'] += dropped
    for s in ('val', 'test') if pairs else ():
        info[s] = {}
        for a, b in pairs:
            idx = split[s][(ing[a] & ing[b])[split[s]]]
            if len(idx) == 0:
                raise ValueError(f'{a} - {b}: no {SPLIT_NAMES[s]} coincidences (no {SPLIT_NAMES[s]} event with both in '
                                 'their gates): lower n_train and n_val, or use more events.')
            chs = [dets[a], dets[b]]
            p, dropped = load(idx, chs)
            file = f'{s}_{a}_{b}.npz'
            save(os.path.join(out, file), p)
            info[s][f'{a} - {b}'] = dict(detectors=[a, b], file=file, n=len(p), channels=chs,
                                         dropped_no_crossing=dropped)
            if s == 'test':
                info[s][f'{a} - {b}']['coincidences'] = int((ing[a] & ing[b]).sum())
    with open(os.path.join(out, 'info.json'), 'w') as f:
        json.dump(info, f, indent=1)
    if figure:
        plot_spectra(E, gates, peaks, os.path.join(out, 'energy.png'))
    return info


def plot_spectra(E, gates, peaks, path):
    """Energy spectra with the photopeak fit and the gate."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8, 2.6 * len(E)))
    axes = fig.subplots(len(E), 1, squeeze=False)
    for ax, d in zip(axes[:, 0], E):
        x, h = _histogram(E[d], SPECTRUM_BINS, None)
        ax.step(x, h, where='mid', color='0.3', lw=0.8)
        p = peaks[d]
        if p is not None:
            v = np.linspace(p['lo'], p['hi'], 200)
            ax.plot(v, p['amplitude'] * np.exp(-0.5 * ((v - p['mean']) / p['sigma']) ** 2) + p['c'] + p['b'] * v,
                    color='#d6604d', lw=1.2, label=f"photopeak {p['mean']:.4g}, {235.48 * p['sigma'] / p['mean']:.1f} % FWHM")
        ax.axvspan(*gates[d], color='#4393c3', alpha=0.2, label=f'gate {gates[d][0]:.4g} - {gates[d][1]:.4g}')
        ax.set_title(d, loc='left', fontsize=9)
        ax.set_ylabel('events')
        ax.legend(fontsize=8, frameon=False)
    axes[-1, 0].set_xlabel('pulse area (data units x samples)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def next_steps(cfg, info):
    """The commands that follow, for this dataset."""
    yml = os.path.relpath(cfg['yaml'])
    if 'test' not in info:
        return f'mltiming train {yml}     # one detector: training singles only, no coincidences to time'
    return f'mltiming train {yml}     # one model per detector\nmltiming infer {yml}     # the CTR table: LED, CFD, network'


def run_prepare(path):
    """`mltiming prepare`: prepare the data of the experiment file at path and print what follows."""
    cfg, x = load_dataset(path)
    info = prepare(cfg, x)
    summary(info)
    print(f"Written to {cfg['out']}\nNext:\n{next_steps(cfg, info)}")
    return info


SPLIT_NAMES = {'train': 'training', 'val': 'validation', 'test': 'test'}
NO_CROSSING = 'no crossing of `threshold` on a rising edge: no pulse, pile-up or a clipped record'


def summary(info):
    """Print the gates, photopeaks and counts of a prepared dataset."""
    for d in info['detectors']:
        p = info['photopeak'][d]
        peak = '' if p is None else f", photopeak {p['mean']:.4g} ({100 * p['resolution_fwhm']:.1f} % FWHM)"
        dropped = info[d]['dropped_no_crossing']
        print(f"{d}: gate {info['gate'][d][0]:.4g} - {info['gate'][d][1]:.4g} ({info['gate_source'][d]}){peak}; "
              f"{info['in_gate'][d]} in the gate; {info[d]['train']} training, {info[d]['val']} validation singles"
              + (f' ({dropped} left out: {NO_CROSSING})' if dropped else ''))
    for pair, t in info.get('test', {}).items():
        dropped = t['dropped_no_crossing'] + info['val'][pair]['dropped_no_crossing']
        print(f"{pair}: {info['val'][pair]['n']} validation and {t['n']} test coincidences ({t['coincidences']} with "
              'both in their gates' + (f'; {dropped} left out: {NO_CROSSING}' if dropped else '') + ')')

