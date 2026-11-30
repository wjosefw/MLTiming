"""Benchmark: one model per detector vs one model shared by both detectors of a coincidence pair.

Variants, each trained with the same settings and seed:
  separate     one model per detector, on that detector's training pulses (as `mltiming train`)
  shared       one model on both detectors' training pulses pooled (as `mltiming train --shared`)
  shared_half  one model on half of each detector's training pulses: as many pulses as one separate model,
               to tell the effect of sharing from that of having twice the data

Each is scored on a coincidence test set: CTR (Gaussian FWHM of the TOF, analysis.coincidence_resolution)
over the whole set and its mean and standard deviation over 10 consecutive subsets.

Training and validation data: one (N, M, 2) file, or one (N, M) file per detector (two files). Test: one
(N, M, 2) file or two event-aligned (N, M) files. One JSON per seed and variant goes to --out (runs already
there are skipped, so an interrupted benchmark resumes); --summarize prints the table.

  python benchmarks/shared_model.py --train T.npy --val V.npy --test C.npy --seeds 42 43 44 --out results/x \\
      --models-dir /somewhere/models
  python benchmarks/shared_model.py --summarize results/x
"""
import argparse
import contextlib
import glob
import io
import json
import os
import time

import numpy as np

from mltiming.analysis import coincidence_resolution, ctr_subsets
from mltiming.config import load_config
from mltiming.data import load_detectors
from mltiming.inference import time_of_flight
from mltiming.training import train_model

VARIANTS = ('separate', 'shared', 'shared_half')


def two_detectors(paths, what):
    detectors = load_detectors(paths)
    if len(detectors) != 2:
        raise SystemExit(f'{what}: expected two detectors, got {len(detectors)}.')
    return [d.pulses for d in detectors]


def score(tof):
    offset, fit = coincidence_resolution(tof)
    subsets = ctr_subsets(tof)
    return dict(ctr_ps = 1000 * fit.fwhm, ctr_err_ps = 1000 * fit.fwhm_err, offset_ps = 1000 * offset,
                subsets_ps = (1000 * subsets).tolist(), subsets_mean_ps = 1000 * float(np.mean(subsets)),
                subsets_sd_ps = 1000 * float(np.std(subsets)))


def run(args):
    train, val = two_detectors(args.train, '--train'), two_detectors(args.val, '--val')
    test = two_detectors(args.test, '--test')
    os.makedirs(args.out, exist_ok = True)
    for seed in args.seeds:
        cfg = load_config(args.config, seed = seed, epochs = args.epochs, model_type = args.model_type)
        for variant in args.variants:
            path = os.path.join(args.out, f'seed{seed}_{variant}.json')
            if os.path.exists(path):
                continue
            tag = f'{cfg.model_type}_seed{seed}_{variant}'
            kw = dict(config = cfg, output_dir = args.models_dir, figures_dir = os.path.join(args.models_dir, 'figures'))
            start = time.time()
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                if variant == 'separate':
                    for k in (0, 1):
                        train_model(train[k], val[k], name = f'{tag}_det{k}', detectors = [f'det{k}'], **kw)
                    checkpoints = [os.path.join(args.models_dir, f'{tag}_det{k}') for k in (0, 1)]
                else:
                    half = variant == 'shared_half'
                    tr = [p[:len(p) // 2] if half else p for p in train]
                    va = [p[:len(p) // 2] if half else p for p in val]
                    train_model(np.concatenate(tr), np.concatenate(va), name = tag, detectors = ['det0', 'det1'], **kw)
                    checkpoints = [os.path.join(args.models_dir, tag)]
            _, _, tof = time_of_flight(checkpoints, test[0], test[1], device = 'cpu')
            result = dict(seed = seed, variant = variant, model_type = cfg.model_type, epochs = cfg.epochs,
                          train_seconds = time.time() - start, checkpoints = checkpoints,
                          n_train = [len(p) for p in train], n_test = len(tof), **score(tof))
            with open(path, 'w') as f:
                json.dump(result, f, indent = 1)
            print(f"seed {seed} {variant:12s} CTR {result['ctr_ps']:.1f} ps (subsets {result['subsets_mean_ps']:.1f} "
                  f"+/- {result['subsets_sd_ps']:.1f})  offset {result['offset_ps']:.1f} ps  "
                  f"{result['train_seconds'] / 60:.0f} min", flush = True)


def summarize(folder):
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(folder, 'seed*_*.json')))]
    by = {v: {r['seed']: r for r in rows if r['variant'] == v} for v in VARIANTS}
    seeds = sorted(set.intersection(*(set(by[v]) for v in VARIANTS if by[v])))
    paper = all('paper_protocol_mean_ps' in r for r in rows)
    print(f'{folder}: seeds {seeds}; ± is the standard deviation over seeds, the paired difference ± its standard error')
    print('| Variant | CTR, whole test set (ps) | CTR, mean of 10 subsets (ps) | vs separate, paired (ps) |'
          + (' Paper protocol (ps) | vs separate, paired (ps) |' if paper else '') + ' Offset (ps) |')
    print('|---|---|---|---|' + ('---|---|' if paper else '') + '---|')

    def column(v, key):
        values = np.array([by[v][s][key] for s in seeds])
        diff = values - np.array([by['separate'][s][key] for s in seeds])
        paired = '' if v == 'separate' else f'{diff.mean():+.1f} ± {diff.std(ddof = 1) / np.sqrt(len(diff)):.1f}'
        return f'{values.mean():.1f} ± {values.std(ddof = 1):.1f}', paired

    for v in VARIANTS:
        if not by[v]:
            continue
        ctr, ctr_paired = column(v, 'ctr_ps')
        sub = np.mean([by[v][s]['subsets_mean_ps'] for s in seeds])
        off = np.array([by[v][s]['offset_ps'] for s in seeds])
        cells = [v, ctr, f'{sub:.1f}', ctr_paired]
        if paper:
            cells += list(column(v, 'paper_protocol_mean_ps'))
        cells.append(f'{off.mean():.0f} ± {off.std(ddof = 1):.0f}')
        print('| ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train', nargs = '+')
    p.add_argument('--val', nargs = '+')
    p.add_argument('--test', nargs = '+')
    p.add_argument('--seeds', nargs = '+', type = int, default = [42, 43, 44])
    p.add_argument('--variants', nargs = '+', choices = VARIANTS, default = list(VARIANTS))
    p.add_argument('--config')
    p.add_argument('--epochs', type = int)
    p.add_argument('--model-type')
    p.add_argument('--out')
    p.add_argument('--models-dir', default = 'benchmark_models')
    p.add_argument('--summarize', metavar = 'FOLDER')
    args = p.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        run(args)
