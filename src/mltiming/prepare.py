"""Prepare the data of an experiment file: raw multi-channel waveforms in, the files `mltiming train` and
`mltiming infer` read out. No code per dataset.

    mltiming prepare experiment.yaml

Steps:
  1. events    an (N, M, C) array of events x samples x channels: .npy (memory-mapped) or .npz (key 'data'), with
               positive, baseline-subtracted pulses (ValueError if a detector's channel looks negative, or its records
               do not start near zero: flip the sign and subtract the baseline first).
  2. energy    the trapezoidal area of the whole record.
  3. gate      per detector [lo, hi] in that energy, from the YAML; else measured: the 511 keV photopeak, fitted as a
               Gaussian on a linear background, and the gate is its mean +- gate_fwhm x FWHM / 2 (default 1 FWHM wide).
  4. splits    coincidences: events with two detectors in their gates. Each detector's first n_train
               coincidences (time order, with any other detector) are its training singles and the next n_val its
               validation singles; every other coincidence of a pair is that pair's test set. Events with one
               detector alone in its gate are not used (with one detector: its training and validation are the
               first events in its gate, and there is no test set). Real pairs: a detector is (timed channel, copy),
               gated on the timed one.
  5. pulses    normalised by mltiming's normalize_by_max; pulses with no crossing of `threshold`
               (mltiming's crop reference) are dropped.

Output (`out:`): {detector}_train.npz, {detector}_val.npz ((N, M), or (N, M, 2) [timed, copy] for detectors given as
[timed, copy]), test_{a}_{b}.npz per detector pair (N, M, 2) with the two detectors' timed channels (a's, then b's),
each with its `time_step` recorded (so no command needs it again), energy.png
(spectra, photopeak fits, gates) and info.json (every setting as used, the photopeaks, the counts).

Its keys of the experiment file (only `data`, `out`, `time_step` and `pairs` are required; the training settings are
mltiming.config's):
  data, out, time_step (ns), pairs (virtual: every channel is a detector; real: the channels in twos, timed then copy)
  detectors           {name: channel} or {name: [timed, copy]}; channels from 0. Default, from `pairs`: virtual,
                      every channel is a detector (ch0, ch1, ...); real, the channels in twos, timed then copy
                      ((0, 1), (2, 3), ...: detectors ch0, ch2, ...)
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
from .preprocessing import normalize_by_max, threshold_crossing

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
    """The dataset keys of the experiment file at `path`, completed with the defaults (module docstring), with the
    time step, threshold and baseline_samples of its training settings. Returns (cfg, events)."""
    exp, train = load_experiment(path)
    from .pairs import pair_type
    cfg = dict(exp, time_step=train.time_step, threshold=train.threshold, baseline_samples=train.baseline_samples,
               pairs=train.pairs)
    x = open_events(cfg['data'])
    nch = x.shape[2]
    copies = pair_type(train.pairs).recorded_copy
    cfg['detectors_given'] = bool(cfg.get('detectors'))
    if cfg['detectors_given']:
        dets = cfg['detectors']
    elif copies:                       # real pairs: the channels go in twos, timed then copy
        if nch % 2:
            raise ValueError(f"{cfg['data']}: {nch} channel{'s' * (nch > 1)}, but {train.pairs} pairs read the channels "
                             'in twos (timed, copy): '
                             'give `detectors` ({name: [timed, copy]})')
        dets = {f'ch{c}': [c, c + 1] for c in range(0, nch, 2)}
    else:                              # every channel is a detector
        dets = {f'ch{c}': c for c in range(nch)}
    cfg['detectors'] = {str(k): (list(v) if isinstance(v, (list, tuple)) else int(v)) for k, v in dets.items()}
    kinds = {isinstance(v, list) for v in cfg['detectors'].values()}
    if len(kinds) > 1:
        raise ValueError('detectors: all single channels, or all [timed, copy] pairs (real pairs)')
    if copies and kinds != {True}:
        raise ValueError(f'{train.pairs} pairs need each detector\'s recorded copy: detectors as {{name: [timed, copy]}}')
    for name, ch in cfg['detectors'].items():
        if isinstance(ch, list) and len(ch) != 2:
            raise ValueError(f'detector {name}: {ch}: a detector is one channel, or [timed, copy]')
    for name, ch in cfg['detectors'].items():
        for c in (ch if isinstance(ch, list) else [ch]):
            if not 0 <= c < nch:
                raise ValueError(f'detector {name}: channel {c} does not exist (the data have {nch}, from 0)')
    gate = cfg.get('gate')
    if gate is not None and not isinstance(gate, dict):
        raise ValueError(f'{path}: `gate` is {{detector: [lo, hi]}} (leave it out to measure it)')
    for k, v in (('gate_fwhm', GATE_FWHM), ('n_train', 15000), ('n_val', 5000)):
        cfg.setdefault(k, v)
    return cfg, x


# ----------------------------------------------------------------------------------------------------------------------
# Preparation
# ----------------------------------------------------------------------------------------------------------------------
BASELINE_TOLERANCE = 0.05   # records must start within this fraction of the pulse maximum of zero


def check_input(x, chans, n=2000, baseline_samples=None):
    """ValueError unless the channels `chans` of events x hold positive, baseline-subtracted pulses (median over the
    first n events: the maximum above minus the minimum, and the first 10 samples, or baseline_samples, within
    BASELINE_TOLERANCE of the maximum around zero)."""
    first = np.asarray(x[:n], np.float64)
    nb = min(10, baseline_samples or 10)
    for c in chans:
        p = first[:, :, c]
        peak, low, lead = np.median(p.max(1)), np.median(p.min(1)), np.median(p[:, :nb])
        if abs(lead) > BASELINE_TOLERANCE * max(abs(peak), abs(low)):
            raise ValueError(f'channel {c}: the records do not start near zero (median of the first {nb} samples '
                             f'{lead:.4g}, pulse maximum {peak:.4g}): MLTiming expects baseline-subtracted pulses. '
                             'Subtract each record\'s baseline first.')
        if -low > peak:
            raise ValueError(f'channel {c}: the pulses look negative (median minimum {low:.4g}, maximum {peak:.4g}): '
                             'MLTiming expects positive pulses. Flip their sign first.')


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
    n = len(x)
    dets = cfg['detectors']
    check_input(x, sorted({c for ch in dets.values() for c in channels(ch)}), baseline_samples=cfg.get('baseline_samples'))

    # Energies of the timed channels, in blocks
    tch = [timed(ch) for ch in dets.values()]
    E = np.concatenate([energies(np.asarray(x[i:i + CHUNK][:, :, tch]))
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

    info = dict(data=cfg['data'], events=n, samples=int(x.shape[1]), time_step=cfg['time_step'],
                pairs=cfg.get('pairs', 'virtual'), detectors=dets, detectors_given=cfg.get('detectors_given', True),
                gate={d: list(g) for d, g in gates.items()},
                gate_source={d: 'given' if d in given else
                             f"measured: photopeak +- {cfg['gate_fwhm']:g} FWHM / 2" for d in dets},
                photopeak={d: (None if p is None else dict(mean=p['mean'], sigma=p['sigma'],
                                                             resolution_fwhm=2.35482 * p['sigma'] / p['mean']))
                           for d, p in peaks.items()},
                in_gate={d: int(ing[d].sum()) for d in dets})
    def save(path, pulses):
        np.savez(path, data=pulses.astype(np.float32), time_step=cfg['time_step'])

    # Splits: a detector's training and validation singles are its first n_train, then n_val, coincidences (events
    # with it and another detector in their gates; with one detector, events in its gate); a pair's test set is every
    # other coincidence of the two
    pairs = list(itertools.combinations(dets, 2))
    both = {(a, b): ing[a] & ing[b] for a, b in pairs}
    nt, nv = cfg['n_train'], cfg['n_val']
    used = {}
    for d, ch in dets.items():
        coinc = np.zeros(n, bool) if pairs else ing[d].copy()
        for (a, b), m in both.items():
            if d in (a, b):
                coinc |= m
        idx = np.flatnonzero(coinc)
        if len(idx) < nt + nv + bool(pairs):
            raise ValueError(f'{d}: {len(idx)} {"coincidences" if pairs else "events in its gate"} for n_train + n_val = '
                             f'{nt + nv}{" and a test set" if pairs else ""}: lower n_train and n_val, or use more events.')
        used[d] = np.zeros(n, bool)
        used[d][idx[:nt + nv]] = True
        tr, dropped_tr = load(idx[:nt], channels(ch))
        va, dropped_va = load(idx[nt:nt + nv], channels(ch))
        if not isinstance(ch, list):
            tr, va = tr[:, :, 0], va[:, :, 0]
        save(os.path.join(out, f'{d}_train.npz'), tr)
        save(os.path.join(out, f'{d}_val.npz'), va)
        info[d] = dict(train=len(tr), val=len(va), dropped_no_crossing=dropped_tr + dropped_va)
    if pairs:
        info['test'] = {}
    for a, b in pairs:
        idx = np.flatnonzero(both[a, b] & ~used[a] & ~used[b])
        if len(idx) == 0:
            raise ValueError(f'{a} - {b}: every coincidence is a training or validation single of {a} or {b}: lower '
                             'n_train and n_val, or use more events.')
        chs = [timed(dets[a]), timed(dets[b])]           # the networks time one channel: copies are for training
        test, dropped = load(idx, chs)
        file = f'test_{a}_{b}.npz'
        save(os.path.join(out, file), test)
        info['test'][f'{a} - {b}'] = dict(detectors=[a, b], file=file, n=len(test), channels=chs,
                                          coincidences=int(both[a, b].sum()),
                                          dropped_no_crossing=dropped)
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


def summary(info):
    """Print the gates, photopeaks and counts of a prepared dataset."""
    for d in info['detectors']:
        p = info['photopeak'][d]
        peak = '' if p is None else f", photopeak {p['mean']:.4g} ({100 * p['resolution_fwhm']:.1f} % FWHM)"
        print(f"{d}: gate {info['gate'][d][0]:.4g} - {info['gate'][d][1]:.4g} ({info['gate_source'][d]}){peak}; "
              f"{info['in_gate'][d]} in the gate; {info[d]['train']} training, {info[d]['val']} validation singles")
    for pair, t in info.get('test', {}).items():
        print(f"test {pair}: {t['n']} coincidences ({t['coincidences']} with both in their gates)")

