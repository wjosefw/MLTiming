"""LED and CFD reference CTRs of a prepared dataset (`mltiming infer` computes them): what a network has to beat on the
same coincidences.

Reads `out/info.json` and each detector pair's test coincidences `out/test_{a}_{b}.npz` (mltiming prepare's output)
and times them on each detector's channel with the package's classical methods:
  LED  mltiming.traditional.leading_edge_time at one level for both detectors, LED_LEVELS (fractions of the maximum:
       the pulses are max-normalised, so this is a constant-fraction leading edge)
  CFD  mltiming.traditional.cfd_time, one (fraction, delay) for both detectors over CFD_FRACTIONS x whole-sample
       delays up to twice the rise of the median pulse (its 2 % crossing to its maximum)
CTR = mltiming.analysis.coincidence_resolution of t_a - t_b (the FWHM of its Gaussian fit, as `mltiming infer`).

Settings are chosen on the even-numbered coincidences and the CTR is reported on the odd ones (held out): picking
the best of many settings on the events it is reported on flatters it (CFD's two-parameter grid by 2-3 ps on the
DRS4 and cable data). The CTR on all events, with the setting chosen on half of them, is given too. One level per detector instead of a shared one gained nothing held out
on those data (2026-12-07), so the settings are shared.

Output in `out`: reference.json (settings, CTRs, the full scans) and reference.png (the scans, the held-out TOF).
"""
import json
import os
import time

import numpy as np

from .analysis import coincidence_resolution
from .preprocessing import threshold_crossing
from .traditional import cfd_time, leading_edge_time

LED_LEVELS = np.round(np.arange(0.02, 0.401, 0.01), 2)
CFD_FRACTIONS = np.round(np.arange(0.02, 0.501, 0.02), 2)
CFD_DELAYS = 24          # number of whole-sample delays, evenly spaced from 1 sample to twice the rise
RISE_FROM = 0.02         # the rise of the median pulse: from this fraction of its maximum to the maximum


def ctr(tof):
    """(CTR, its error) in ps of the finite entries of tof; NaN if mltiming's coincidence_resolution finds no CTR (the
    fit fails, or is not the peak of the distribution: a setting timing in the noise, locked to the sampling grid,
    can put the TOF on a lattice whose central spike reads as 34 ps on the cable data)."""
    tof = tof[np.isfinite(tof)]
    try:
        fit = coincidence_resolution(tof)[1]
    except (RuntimeError, ValueError):
        return np.nan, np.nan
    return 1000 * fit.fwhm, 1000 * fit.fwhm_err


def rise_samples(p):
    """Samples from the median pulse's RISE_FROM crossing to its maximum."""
    med = np.median(p, 0)
    return float(med.argmax() - threshold_crossing(med, RISE_FROM))


def edge_crops(p, length, before, threshold=0.1):
    """Each pulse cut to `length` samples starting `before` samples ahead of its `threshold` crossing (indices clipped
    to the record), and the start sample of each crop: cfd_time on the crops plus start x time step is cfd_time on the
    full pulses, at a fraction of the cost."""
    c = threshold_crossing(p, threshold)
    start = np.floor(np.where(np.isfinite(c), c, p.argmax(1))).astype(int) - before
    idx = np.clip(start[:, None] + np.arange(length), 0, p.shape[1] - 1)
    return np.take_along_axis(p, idx, 1), start


def scan(ta, tb, halves):
    """CTR (ps) of every setting (leading axes of ta, tb) on each half: {half: (CTR, error) arrays}."""
    shape = ta.shape[:-1]
    out = {}
    for name, s in halves.items():
        r = np.array([ctr(ta[i][s] - tb[i][s]) for i in np.ndindex(shape)])
        out[name] = (r[:, 0].reshape(shape), r[:, 1].reshape(shape))
    return out


def reference_pair(pa, pb, ts):
    """LED and CFD references of one pair of (N, M) max-normalised pulse sets, row i the same event in both."""
    n = len(pa)
    halves = {'select': slice(0, n, 2), 'held_out': slice(1, n, 2), 'all': slice(None)}
    res = {}

    led = [np.array([leading_edge_time(p, ts, t) for t in LED_LEVELS]) for p in (pa, pb)]
    sc = scan(*led, halves)
    i = int(np.nanargmin(sc['select'][0]))
    res['LED'] = dict(setting=dict(level=float(LED_LEVELS[i])),
                      ctr_held_out=float(sc['held_out'][0][i]), err_held_out=float(sc['held_out'][1][i]),
                      ctr_all=float(sc['all'][0][i]), err_all=float(sc['all'][1][i]),
                      scan=dict(level=LED_LEVELS.tolist(), **{h: sc[h][0].tolist() for h in halves}))
    tofs = {'LED': led[0][i] - led[1][i]}

    rise = max(rise_samples(pa), rise_samples(pb))
    delays = np.unique(np.round(np.linspace(1, 2 * rise, CFD_DELAYS)).astype(int))
    before = int(np.ceil(rise)) + 5
    cfd = []
    for p in (pa, pb):
        tail = np.nanpercentile(p.argmax(1) - threshold_crossing(p, 0.1), 99.9)
        crop, start = edge_crops(p, before + int(np.ceil(tail)) + int(delays[-1]) + 5, before)
        cfd.append(np.array([[cfd_time(crop, f, d * ts, ts) for d in delays] for f in CFD_FRACTIONS]) + start * ts)
    sc = scan(*cfd, halves)
    i, j = np.unravel_index(np.nanargmin(sc['select'][0]), sc['select'][0].shape)
    res['CFD'] = dict(setting=dict(fraction=float(CFD_FRACTIONS[i]), delay_ns=float(delays[j] * ts)),
                      ctr_held_out=float(sc['held_out'][0][i, j]), err_held_out=float(sc['held_out'][1][i, j]),
                      ctr_all=float(sc['all'][0][i, j]), err_all=float(sc['all'][1][i, j]),
                      scan=dict(fraction=CFD_FRACTIONS.tolist(), delay_ns=(delays * ts).tolist(),
                                **{h: sc[h][0].tolist() for h in halves}))
    tofs['CFD'] = cfd[0][i, j] - cfd[1][i, j]
    return res, tofs


def plot(results, tofs, path):
    import matplotlib.pyplot as plt

    from mltiming.analysis import plot_coincidence

    pairs = list(results)
    fig, axes = plt.subplots(len(pairs), 3, figsize=(15, 4.2 * len(pairs)), squeeze=False)
    for row, pair in zip(axes, pairs):
        led, cfd = results[pair]['LED'], results[pair]['CFD']
        ax = row[0]
        for h, style in (('select', '-'), ('held_out', '--')):
            ax.plot(100 * np.array(led['scan']['level']), led['scan'][h], style, label=f"LED, {h.replace('_', '-')} half")
            best = np.nanmin(np.array(cfd['scan'][h], float), 1)
            ax.plot(100 * np.array(cfd['scan']['fraction']), best, style, label=f"CFD best delay, {h.replace('_', '-')} half")
        ax.set_xlabel('LED level / CFD fraction (% of the maximum)')
        ax.set_ylabel('CTR (ps)')
        ax.set_title(pair)
        ax.legend(fontsize=8)
        ax = row[1]
        grid = np.array(cfd['scan']['select'], float)
        im = ax.pcolormesh(cfd['scan']['delay_ns'], 100 * np.array(cfd['scan']['fraction']), grid,
                           vmax=np.nanmin(grid) * 1.3, shading='nearest')
        ax.plot(cfd['setting']['delay_ns'], 100 * cfd['setting']['fraction'], 'r+', ms=12)
        fig.colorbar(im, ax=ax, label='CTR (ps), selection half')
        ax.set_xlabel('CFD delay (ns)')
        ax.set_ylabel('CFD fraction (%)')
        plt.sca(row[2])
        for m in ('LED', 'CFD'):
            if np.isfinite(results[pair][m]['ctr_held_out']):
                plot_coincidence(tofs[pair][m][1::2], label=f'{m} (held-out half)')
            else:                                         # no CTR on the held-out half (ctr): no fit to draw
                row[2].plot([], [], ' ', label=f'{m}: no CTR on the held-out half')
        row[2].legend(fontsize=8)
        row[2].set_xlabel(r'$\Delta t$ - offset (ns)')
        row[2].set_ylabel('Counts')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def coincidences(out, t):
    """A pair's test or validation coincidences (N, M, 2), its two detectors' channels: info.json's entry t."""
    return np.load(os.path.join(out, t['file']))['data']


def ctr_at(x, ts, chosen):
    """{'LED': (CTR, error), 'CFD': (CTR, error)} in ps of coincidences x (N, M, 2) at the settings chosen for their
    pair (`chosen`: reference.json's entry)."""
    a, b = (np.asarray(x[:, :, k], np.float64) for k in (0, 1))
    level, cfd = chosen['LED']['setting']['level'], chosen['CFD']['setting']
    return {'LED': ctr(leading_edge_time(a, ts, level) - leading_edge_time(b, ts, level)),
            'CFD': ctr(cfd_time(a, cfd['fraction'], cfd['delay_ns'], ts) - cfd_time(b, cfd['fraction'], cfd['delay_ns'], ts))}


def reference(out):
    """The LED and CFD references of every detector pair in a prepared dataset `out`; writes reference.json and
    reference.png there. Returns (the reference.json content, {pair: {'LED': tof, 'CFD': tof}}: the TOF (ns) of every
    test coincidence at the chosen settings)."""
    with open(os.path.join(out, 'info.json')) as f:
        info = json.load(f)
    if 'test' not in info:
        raise ValueError(f'{out}: no test set (mltiming prepare writes one per pair of detectors)')
    ts = info['time_step']
    results, tofs = {}, {}
    for pair, t in info['test'].items():
        t0 = time.time()
        x = coincidences(out, t)
        results[pair], tofs[pair] = reference_pair(np.asarray(x[:, :, 0], np.float64),
                                                   np.asarray(x[:, :, 1], np.float64), ts)
        results[pair]['coincidences'] = len(x)
        print(f'{pair}: {len(x)} coincidences ({time.time() - t0:.0f} s)')
        for m, r in results[pair].items():
            if m in ('LED', 'CFD'):
                s = ', '.join(f'{k} {v:g}' for k, v in r['setting'].items())
                print(f"  {m}: {s}; CTR {r['ctr_held_out']:.1f} +/- {r['err_held_out']:.1f} ps (held-out half), "
                      f"{r['ctr_all']:.1f} +/- {r['err_all']:.1f} ps (all events)")
    res = dict(time_step=ts, pairs=results)
    with open(os.path.join(out, 'reference.json'), 'w') as f:
        json.dump(res, f, indent=1)
    plot(results, tofs, os.path.join(out, 'reference.png'))
    print('Saved', os.path.join(out, 'reference.json'), 'and reference.png')
    return res, tofs
