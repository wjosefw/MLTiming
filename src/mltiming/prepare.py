"""Prepare a new dataset: raw multi-channel waveforms in, the files `mltiming train`, `mltiming reference` and
`mltiming infer` read out. One YAML file describes the dataset; no code per dataset.

    mltiming prepare dataset.yaml

Steps:
  1. events    an (N, M, C) array of events x samples x channels: .npy (memory-mapped) or .npz (key 'data').
  2. polarity  +1 / -1 per channel, from the YAML; else measured (sign of the mean pulse's extremum).
  3. baseline  `baseline: [first, last]` samples are averaged and subtracted per pulse; without it the data are taken
               as baseline-subtracted (a warning if the records do not start near zero).
  4. energy    the trapezoidal area of the pulse (polarity applied) from integration_window[0] samples before its
               maximum to integration_window[1] after it, within the record (default [150, 500]).
  5. gate      per detector [lo, hi] in that energy, from the YAML; else measured: the 511 keV photopeak, fitted as a
               Gaussian on a linear background, and the gate is its mean +- gate_fwhm x FWHM / 2 (default 1 FWHM wide).
  6. splits    test = coincidences, events with every detector in its gate (time order, n_test of them, default
               all); training singles of a detector = events with it in its gate but not in the test set (time
               order: n_train, then n_val; if fewer, split in that ratio; an error if a split would be empty). Real
               pairs: a detector is (timed channel, copy), gated on the timed one.
  7. pulses    polarity applied, normalised by mltiming's normalize_by_max; pulses with no crossing of `threshold`
               (mltiming's crop reference) are dropped.

Output (`out:`): {detector}_train.npz, {detector}_val.npz ((N, M), or (N, M, 2) for real pairs), test.npz (N, M, C) with
the detectors' channels in order, each with its `time_step` recorded (so no command needs it again), energy.png
(spectra, photopeak fits, gates) and info.json (every setting as used, the photopeaks, the counts). The commands to
train and evaluate are printed at the end.

YAML keys (only `data`, `out` and `time_step` are required):
  data, out, time_step (ns)
  detectors           {name: channel} or, for real pairs, {name: [timed, copy]}; channels from 0. Default: every
                      channel (ch0, ch1, ...)
  polarity            1, -1, or one per channel (default: measured)
  baseline            [first, last] samples (default: none, the data are baseline-subtracted)
  integration_window  [before, after] samples, or one per channel (default [150, 500])
  gate                {name: [lo, hi]} (default: measured)
  gate_fwhm           measured gate width in photopeak FWHM (default 1.0)
  photopeak_search    {name: [lo, hi]}: where to look for the photopeak (default: the highest-energy clear peak)
  n_events, n_train, n_val, n_test   (default: all, 15000, 5000, all)
  threshold           0.1 (also the crop threshold of the models trained by `mltiming run`)
plus, for `mltiming run`, what to train: models, pairs, train (see mltiming.pipeline).
"""
import json
import os
import warnings

import numpy as np

from .config import read_dataset_file
from .preprocessing import normalize_by_max, threshold_crossing

INTEGRATION_WINDOW = (150, 500)   # samples before and after the pulse maximum
GATE_FWHM = 1.0                   # measured gate width in photopeak FWHM (the past follow-up datasets: 1)
SPECTRUM_BINS = 400               # energy histogram bins
CHUNK = 20000                     # events per block


# ----------------------------------------------------------------------------------------------------------------------
# Energy and photopeak
# ----------------------------------------------------------------------------------------------------------------------
def energies(x, polarity, window, baseline=None):
    """Pulse areas (n, C) of events x (n, M, C): polarity applied in float32, then the trapezoidal integral (float64, volts x samples) from window[c][0] samples before each pulse's maximum to
    window[c][1] after it, within the record; float32. baseline: (first, last) samples averaged and subtracted first."""
    x = np.asarray(x, np.float32)
    n, ns, nch = x.shape
    out = np.zeros((n, nch), np.float32)
    for c in range(nch):
        z = (x[:, :, c] * np.float32(polarity[c])).astype(np.float64)
        if baseline is not None:
            z = z - z[:, baseline[0]:baseline[1] + 1].mean(1, keepdims=True)
        area = np.zeros((n, ns))
        area[:, 1:] = np.cumsum((z[:, 1:] + z[:, :-1]) / 2, 1)
        peak = np.argmax(z, 1)
        before, after = window[c]
        lo, hi = np.maximum(0, peak - before), np.minimum(ns - 1, peak + after)
        out[:, c] = area[np.arange(n), hi] - area[np.arange(n), lo]
    return out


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
def per_channel(v, n, pair=False):
    """One value for every channel, or a list of n (pair: each value is a [before, after] pair)."""
    single = not isinstance(v, (list, tuple)) or (pair and not isinstance(v[0], (list, tuple)))
    if single:
        return [v] * n
    if len(v) != n:
        raise ValueError(f'{v}: one value for every channel, or one per channel ({n})')
    return list(v)


def open_events(path):
    """The events (N, M, C): .npy (memory-mapped, only the events used are read) or .npz (key 'data')."""
    if path.endswith('.npy'):
        x = np.load(path, mmap_mode='r')
    elif path.endswith('.npz'):
        with np.load(path) as f:
            if 'data' not in f:
                raise ValueError(f"{path}: no 'data' array (the events)")
            x = f['data']
    else:
        raise ValueError(f'{path}: the events must be a NumPy array, .npy or .npz (key \'data\'), events x samples x '
                         'channels; save other formats with numpy first')
    if x.ndim == 2:
        x = x[:, :, None]
    if x.ndim != 3:
        raise ValueError(f'{path}: expected (N, M, C) events, got {x.shape}')
    return x


def load_dataset(path):
    """The dataset YAML, completed with the defaults (module docstring); its run keys (models, pairs, train) are left
    as they are. Returns (cfg, events)."""
    cfg = read_dataset_file(path)
    for k in ('data', 'out', 'time_step'):
        if cfg.get(k) is None:
            raise ValueError(f'{path}: `{k}` is required')
    x = open_events(cfg['data'])
    nch = x.shape[2]
    dets = cfg.get('detectors') or {f'ch{c}': c for c in range(nch)}
    cfg['detectors'] = {str(k): (list(v) if isinstance(v, (list, tuple)) else int(v)) for k, v in dets.items()}
    kinds = {isinstance(v, list) for v in cfg['detectors'].values()}
    if len(kinds) > 1:
        raise ValueError('detectors: all single channels, or all [timed, copy] pairs (real pairs)')
    for name, ch in cfg['detectors'].items():
        for c in (ch if isinstance(ch, list) else [ch]):
            if not 0 <= c < nch:
                raise ValueError(f'detector {name}: channel {c} does not exist (the data have {nch}, from 0)')
    pol = cfg.get('polarity')
    cfg['polarity'] = None if pol is None else [int(p) for p in per_channel(pol, nch)]
    win = cfg.get('integration_window', list(INTEGRATION_WINDOW))
    cfg['integration_window'] = [list(w) for w in per_channel(win, nch, pair=True)]
    gate = cfg.get('gate')
    if gate is not None and not isinstance(gate, dict):
        raise ValueError(f'{path}: `gate` is {{detector: [lo, hi]}} (leave it out to measure it)')
    for k, v in (('gate_fwhm', GATE_FWHM), ('n_train', 15000), ('n_val', 5000), ('threshold', 0.1)):
        cfg.setdefault(k, v)
    return cfg, x


# ----------------------------------------------------------------------------------------------------------------------
# Preparation
# ----------------------------------------------------------------------------------------------------------------------
def measure_polarity(x, n=2000):
    mean = np.asarray(x[:n], np.float64).mean(0)                                # (M, C)
    return [1 if mean[:, c].max() >= -mean[:, c].min() else -1 for c in range(mean.shape[1])]


def timed(ch):
    return ch[0] if isinstance(ch, list) else ch


def channels(ch):
    return ch if isinstance(ch, list) else [ch]


def prepare(cfg, x, figure=True):
    """Prepare the dataset of a load_dataset'ed cfg from its events x. Writes cfg['out'] (module docstring) and returns
    the info dict."""
    out = cfg['out']
    os.makedirs(out, exist_ok=True)
    if cfg.get('n_events'):
        x = x[:cfg['n_events']]
    n, nch = len(x), x.shape[2]
    dets = cfg['detectors']
    pol = cfg['polarity'] or measure_polarity(x)
    base = cfg.get('baseline')
    first = np.asarray(x[:2000], np.float64) * np.array(pol)[None, None, :]
    lead = np.median(first[:, :10, :], (0, 1)) if base is None else 0
    if base is None and np.any(np.abs(lead) > 0.05 * np.median(first.max(1), 0)):
        warnings.warn(f'the records do not start near zero (median of the first samples {np.round(lead, 4).tolist()}): '
                      'set `baseline: [first, last]` if they are not baseline-subtracted')

    # Energies of the timed channels, in blocks
    tch = [timed(ch) for ch in dets.values()]
    E = np.concatenate([energies(np.asarray(x[i:i + CHUNK][:, :, tch]), [pol[c] for c in tch],
                                 [cfg['integration_window'][c] for c in tch], base)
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
    both = np.all([ing[d] for d in dets], axis=0) if len(dets) > 1 else np.zeros(n, bool)

    def load(idx, chs):
        """Polarity applied, baseline removed, max-normalised pulses (n, M, len(chs)); those every channel times."""
        p = np.asarray(x[idx][:, :, chs], np.float32) * np.array([pol[c] for c in chs], np.float32)
        if base is not None:
            p = p - p[:, base[0]:base[1] + 1].mean(1, keepdims=True)
        p = normalize_by_max(p)
        ok = np.all([np.isfinite(threshold_crossing(p[:, :, k], cfg['threshold'])) for k in range(len(chs))], axis=0)
        return p[ok], int((~ok).sum())

    info = dict(data=cfg['data'], events=n, samples=int(x.shape[1]), time_step=cfg['time_step'],
                detectors=dets, polarity=[int(p) for p in pol],
                polarity_source='given' if cfg['polarity'] else 'measured', baseline=base,
                integration_window=cfg['integration_window'],
                gate={d: list(g) for d, g in gates.items()},
                gate_source={d: 'given' if d in given else
                             f"measured: photopeak +- {cfg['gate_fwhm']:g} FWHM / 2" for d in dets},
                photopeak={d: (None if p is None else dict(mean=p['mean'], sigma=p['sigma'],
                                                             resolution_fwhm=2.35482 * p['sigma'] / p['mean']))
                           for d, p in peaks.items()},
                in_gate={d: int(ing[d].sum()) for d in dets}, coincidences=int(both.sum()))
    def save(path, pulses):
        np.savez(path, data=pulses.astype(np.float32), time_step=cfg['time_step'])

    in_test = np.zeros(n, bool)
    if len(dets) > 1:
        idx = np.flatnonzero(both)[:cfg.get('n_test')]
        in_test[idx] = True
        chs = [c for ch in dets.values() for c in channels(ch)]
        test, dropped = load(idx, chs)
        save(os.path.join(out, 'test.npz'), test)
        info['test'] = dict(n=len(test), channels=chs, dropped_no_crossing=dropped)
    nt, nv = cfg['n_train'], cfg['n_val']
    for d, ch in dets.items():
        idx = np.flatnonzero(ing[d] & ~in_test)[:int(1.2 * (nt + nv))]        # spare for dropped pulses
        p, dropped = load(idx, channels(ch))
        p = p[:nt + nv]
        p = p[:, :, 0] if not isinstance(ch, list) else p
        k = nt if len(p) == nt + nv else int(round(len(p) * nt / (nt + nv)))  # short: split in the asked ratio
        if k == 0 or k == len(p):
            raise ValueError(f'{d}: {len(p)} singles in the gate outside the test set, too few for a training and '
                             f'a validation set ({nt} + {nv} asked): use more events (n_events), fewer test events '
                             '(n_test), or a wider gate.')
        save(os.path.join(out, f'{d}_train.npz'), p[:k])
        save(os.path.join(out, f'{d}_val.npz'), p[k:])
        info[d] = dict(train=k, val=len(p) - k, dropped_no_crossing=dropped)
        if len(p) < nt + nv:
            print(f'{d}: only {len(p)} singles in the gate outside the test set ({nt} + {nv} asked): {k} training, '
                  f'{len(p) - k} validation')
    json.dump(info, open(os.path.join(out, 'info.json'), 'w'), indent=1)
    if figure:
        plot_spectra(E, gates, peaks, os.path.join(out, 'energy.png'))
    return info


def plot_spectra(E, gates, peaks, path):
    """Energy spectra with the photopeak fit and the gate."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(E), 1, figsize=(8, 2.6 * len(E)), squeeze=False)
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
    plt.close(fig)


def next_steps(cfg, info):
    """The commands that follow, for this dataset."""
    out, yml = os.path.relpath(cfg['out']), os.path.relpath(cfg['yaml'])
    dets = list(info['detectors'])
    real = isinstance(next(iter(info['detectors'].values())), list)
    lines = [f'mltiming run {yml}     # all of it: LED / CFD reference, training (models, pairs, train), CTR table',
             '# or step by step:']
    if 'test' in info:
        lines.append(f'mltiming reference {yml}     # the LED / CFD CTRs to beat')
    for d in dets:
        lines.append(f'mltiming train --data {out}/{d}_train.npz --val-data {out}/{d}_val.npz --name CNN_{d}'
                     + (' --channels 0' if real else ''))
    if 'test' in info and len(dets) == 2:
        ch = [info['test']['channels'].index(timed(info['detectors'][d])) for d in dets]
        lines.append(f'mltiming infer --checkpoint Trained_Models/CNN_{dets[0]} Trained_Models/CNN_{dets[1]} '
                     f'--data {out}/test.npz --channels {ch[0]} {ch[1]}')
    return '\n'.join(lines)


def run_prepare(path):
    """`mltiming prepare`: prepare the dataset of the YAML file at path and print what follows."""
    cfg, x = load_dataset(path)
    info = prepare(cfg, x)
    summary(info)
    print(f"Written to {cfg['out']}\nNext:\n{next_steps(cfg, info)}")
    return info


def summary(info):
    """Print the gates, photopeaks and counts of a prepared dataset."""
    for d in info['detectors']:
        p = info['photopeak'][d]
        peak = '' if p is None else f", photopeak {p['mean']:.4g} ({100 * p['resolution_fwhm']:.1f} % FWHM)"
        print(f"{d}: gate {info['gate'][d][0]:.4g} - {info['gate'][d][1]:.4g} ({info['gate_source'][d]}){peak}; "
              f"{info['in_gate'][d]} in the gate; {info[d]['train']} training, {info[d]['val']} validation singles")
    if 'test' in info:
        print(f"test: {info['test']['n']} coincidences ({info['coincidences']} in every gate)")
    print(f"polarity {info['polarity']} ({info['polarity_source']})")

