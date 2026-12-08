"""Command line: `mltiming run / prepare / reference / train / infer / config` (also `python -m mltiming ...`)."""
import argparse
import os
import sys

import numpy as np

from .analysis import SUB_SAMPLE_CTR
from .config import for_detectors, load_config
from .data import check_pulses, file_time_step, load_detectors, same_time_step

VAL_FRACTION = 0.25    # without --val-data, the last quarter of each detector's events is held out for validation
NBINS = 51             # bins of infer's histogram

TRAIN_EXAMPLES = """
examples (settings, time step included, in --config my.yaml: `mltiming config > my.yaml` writes the defaults; a .npz
file from `mltiming prepare` or `python -m mltiming.synthetic` records its time step):
  # one detector per file: one model each (default name: <model>_<pairs>_<file name>)
  mltiming train --config my.yaml --data detA_train.npz --val-data detA_val.npz
  # coincidence file (N, M, 2): one model per channel, or one channel only
  mltiming train --config my.yaml --data coinc_train.npz --val-data coinc_val.npz
  mltiming train --config my.yaml --data coinc_train.npz --val-data coinc_val.npz --channels 1
  # one model shared by both detectors (their pulses pooled)
  mltiming train --config my.yaml --data coinc_train.npz --val-data coinc_val.npz --shared
  # real pairs: each detector recorded twice (split signal, e.g. a cable delay), an (N, M, 4) file with channels
  # (0, 1) for one detector and (2, 3) for the other (timed channel, then copy); in real.yaml:
  #   pairs: real
  #   copy_delay_ns: [1.0, 1.0]     # copy after timed channel, ns, one per detector
  mltiming train --config real.yaml --data coinc4_train.npz --val-data coinc4_val.npz
  # time on channel 1 with channel 0 as its copy (the copy then comes first: a negative delay)
  mltiming train --config real.yaml --data coinc4_train.npz --val-data coinc4_val.npz --channels 1 0
"""

INFER_EXAMPLES = """
examples (--time-step only for files that do not record it, e.g. .npy):
  # timestamps of one detector
  mltiming infer --checkpoint models/CNN_virtual_detA --data detA_test.npz
  # coincidence: one (N, M, 2) file or two event-aligned (N, M) files, one checkpoint per detector
  mltiming infer --checkpoint models/CNN_virtual_ch0 models/CNN_virtual_ch1 --data coinc_test.npz
  mltiming infer --time-step 0.2 --checkpoint models/CNN_virtual_detA models/CNN_virtual_detB --data detA.npy detB.npy
  # coincidence with a shared model
  mltiming infer --checkpoint models/CNN_virtual_shared --data coinc_test.npz
  # a model trained on real pairs times one channel, like any other: pick the timed channels of an (N, M, 4) file
  mltiming infer --checkpoint models/CNN_real_ch0 models/CNN_real_ch2 --data coinc4_test.npz --channels 0 2
"""


def _time_step(given, paths):
    """The data's sampling step: recorded in the .npz files, else `given`; ValueError if both are set and differ."""
    recorded = file_time_step(paths)
    if recorded is not None and given is not None and not same_time_step(recorded, given):
        raise ValueError(f'the time step given ({given:g} ns) is not the one the data files record ({recorded:g} ns)')
    return recorded if recorded is not None else given


def _split_validation(detectors, fraction):
    """Hold out the last `fraction` of each detector's events for validation."""
    train, val = [], []
    for d in detectors:
        n_val = max(1, int(round(fraction * len(d.pulses))))
        train.append(type(d)(d.label, d.pulses[:-n_val]))
        val.append(type(d)(d.label, d.pulses[-n_val:]))
    return train, val


def train(args):
    from dataclasses import replace

    from .config import require_time_step
    from .training import train_model
    cfg = load_config(args.config)
    cfg = replace(cfg, time_step = _time_step(cfg.time_step, args.data + (args.val_data or [])))
    require_time_step(cfg)
    detectors = load_detectors(args.data, args.channels, cfg.pairs)
    configs = for_detectors(cfg, len(detectors))
    if args.val_data:
        val_detectors = load_detectors(args.val_data, args.channels, cfg.pairs)
        if [d.label for d in val_detectors] != [d.label for d in detectors]:
            # Labels follow file names for one-detector files: match by position instead
            if len(val_detectors) != len(detectors):
                raise ValueError(f'--val-data gives {len(val_detectors)} detector(s), --data {len(detectors)}')
            val_detectors = [type(v)(d.label, v.pulses) for d, v in zip(detectors, val_detectors)]
    else:
        print(f"No --val-data: the last {100 * VAL_FRACTION:.0f} % of each detector's events are used for validation")
        detectors, val_detectors = _split_validation(detectors, VAL_FRACTION)

    # Checkpoint names: --name as given for a single model; else <name or model_pairs>_<detector> or _shared
    base = args.name or f'{cfg.model_type}_{cfg.pairs}'
    kw = dict(output_dir = args.output_dir)
    if args.shared:
        if any(c.settings != configs[0].settings for c in configs):
            raise ValueError('a shared model takes one value of each setting: the config gives one per detector')
        labels = [d.label for d in detectors]
        print(f'Training one model shared by {", ".join(labels)}')
        train_model(np.concatenate([d.pulses for d in detectors]), np.concatenate([v.pulses for v in val_detectors]),
                    configs[0], name = args.name or f'{base}_shared', detectors = labels, **kw)
        return
    for d, v, c in zip(detectors, val_detectors, configs):
        name = args.name if args.name and len(detectors) == 1 else f'{base}_{d.label}'
        train_model(d.pulses, v.pulses, c, name = name, detectors = [d.label], **kw)


def infer(args):
    import matplotlib.pyplot as plt

    from .analysis import plot_coincidence
    from .inference import check_time_step, load_checkpoint, predict

    detectors = load_detectors(args.data, args.channels)
    if len(detectors) > 2:
        raise ValueError(f"--data gives {len(detectors)} detectors ({', '.join(d.label for d in detectors)}): "
                         "pick one or two with --channels")
    if len(args.checkpoint) not in (1, len(detectors)):
        raise ValueError(f'give one checkpoint (used for every detector) or one per detector ({len(detectors)})')
    if len(detectors) == 2 and len(detectors[0].pulses) != len(detectors[1].pulses):
        a, b = detectors
        raise ValueError(f'{a.label} and {b.label} have different numbers of events ({len(a.pulses)} and '
                         f'{len(b.pulses)}): coincidence needs row i of both to be the same event')
    for d in detectors:
        check_pulses(d.pulses, d.label)
    models = [load_checkpoint(c) for c in args.checkpoint]
    models = models * len(detectors) if len(models) == 1 else models
    time_step = _time_step(args.time_step, args.data)
    if time_step is None:
        trained = sorted({m[1]['time_step_ns'] for m in models})
        raise ValueError("the sampling step of the data is not known: give it with --time-step (ns), or record it in "
                         f".npz data files as 'time_step'. The checkpoint(s) were trained at "
                         f"{', '.join(f'{t:g}' for t in trained)} ns")
    for path, m in zip(args.checkpoint, models):
        try:
            check_time_step(m[1], time_step)
        except ValueError as e:
            raise ValueError(f'{path}: {e}') from None
    figure = os.path.splitext(args.output)[0] + '.png'
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok = True)

    if len(detectors) == 1:
        times = predict(models[0], detectors[0].pulses, time_step = time_step)
        print(f'{detectors[0].label}: {len(times)} events')
        np.savetxt(args.output, times, fmt = '%.6f', header = f't_{detectors[0].label} (ns)')
        plt.figure()
        plt.hist(times, bins = NBINS)
        plt.xlabel('Predicted time (ns)')
        plt.ylabel('Counts')
    else:
        a, b = detectors
        t0, t1 = predict(models[0], a.pulses, time_step = time_step), predict(models[1], b.pulses, time_step = time_step)
        tof = t0 - t1
        plt.figure()
        print(f'{len(tof)} coincidences, {a.label} - {b.label}')
        if not np.isfinite(tof).all():
            print(f'{(~np.isfinite(tof)).sum()} of them without a timestamp on one detector (no threshold crossing): '
                  'left out of the CTR')
        try:
            offset, fit = plot_coincidence(tof, nbins = NBINS, label = f'TOF {a.label} - {b.label}')
            plt.xlabel(r'$\Delta t$ - offset (ns)')
            print(f'Offset (peak of the TOF distribution): {offset * 1000:.2f} ps')
            print(f'CTR (FWHM): {fit.fwhm * 1000:.2f} +/- {fit.fwhm_err * 1000:.2f} ps')
            if fit.fwhm < SUB_SAMPLE_CTR * time_step:
                print(f'Warning: a CTR below {SUB_SAMPLE_CTR:g} of the sampling step ({time_step:g} ns) usually means '
                      'times locked to the sampling grid (e.g. an undertrained model timing every event at its edge '
                      'sample), not a real resolution: check the TOF histogram.')
        except RuntimeError as e:          # no CTR: the timestamps are still saved, and their histogram
            print(f'No CTR: {e}')
            plt.hist(tof - np.median(tof[np.isfinite(tof)]), bins = NBINS)
            plt.xlabel(r'$\Delta t$ - median (ns)')
        plt.ylabel('Counts')
        np.savetxt(args.output, np.column_stack([t0, t1, tof]), fmt = '%.6f',
                   header = f't_{a.label} t_{b.label} tof (ns)')
    plt.savefig(figure)
    plt.close()
    print('Saved', args.output, 'and', figure)


def prepare(args):
    from .prepare import run_prepare
    run_prepare(args.dataset)


def reference(args):
    from .reference import run_reference
    run_reference(args.dataset)


def run(args):
    from .pipeline import run as run_pipeline
    run_pipeline(args.dataset)


def config(args):
    with open(os.path.join(os.path.dirname(__file__), 'default.yaml')) as f:
        sys.stdout.write(f.read())


DATASET_HELP = 'the dataset YAML file (keys: python -c "import mltiming.prepare as p; help(p)")'


def main(argv = None):
    import matplotlib
    matplotlib.use('Agg')                  # the commands only save figures
    from . import __version__
    parser = argparse.ArgumentParser(prog = 'mltiming', description = 'Train timing networks on singles and time pulses.')
    parser.add_argument('--version', action = 'version', version = f'mltiming {__version__}')
    sub = parser.add_subparsers(dest = 'command', required = True)

    p = sub.add_parser('run', help = 'one dataset YAML to the CTR table: prepare, LED / CFD reference, train, time',
                       description = 'Prepare the dataset, compute its LED / CFD reference, train the models it lists '
                                     '(models, pairs, train) and write the CTR table (out/results.md). Steps whose '
                                     'settings did not change are skipped.')
    p.add_argument('dataset', help = DATASET_HELP)
    p.set_defaults(func = run)

    p = sub.add_parser('prepare', help = 'raw (N, M, C) waveforms -> training singles and test coincidences',
                       description = 'Energy, photopeak gate and splits of a dataset described by one YAML file '
                                     '(positive, baseline-subtracted pulses); writes .npz files that record their '
                                     'time step.')
    p.add_argument('dataset', help = DATASET_HELP)
    p.set_defaults(func = prepare)

    p = sub.add_parser('reference', help = 'LED and CFD reference CTRs of a prepared dataset',
                       description = 'LED level and CFD (fraction, delay) chosen on half the test coincidences, '
                                     'CTR reported on the other half and on all.')
    p.add_argument('dataset', help = DATASET_HELP)
    p.set_defaults(func = reference)

    p = sub.add_parser('train', help = 'train one model per detector, or one shared model',
                       epilog = TRAIN_EXAMPLES, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', nargs = '+', required = True,
                   help = 'training pulses: (N, M) files, one detector each, or (N, M, C) files (.npy, or .npz with key "data")')
    p.add_argument('--val-data', nargs = '+', help = f'validation pulses, laid out as --data (default: the last '
                                                     f'{100 * VAL_FRACTION:.0f} %% of each detector\'s events)')
    p.add_argument('--channels', nargs = '+', type = int,
                   help = 'channels of (N, M, C) files to train on (default: all); with real pairs (pairs: real in '
                          'the config), read in pairs (timed channel, copy): default (0, 1), (2, 3), ...')
    p.add_argument('--shared', action = 'store_true', help = 'train one model on the pulses of every detector pooled')
    p.add_argument('--config', help = 'YAML file of settings (`mltiming config` prints the defaults)')
    p.add_argument('--name', help = 'checkpoint name of a single or shared model (default: <model>_<pairs>_<detector>, '
                                    'or <model>_<pairs>_shared); with several detectors, the prefix of <name>_<detector>')
    p.add_argument('--output-dir', default = 'models', help = 'where checkpoints are saved (figures in its figures/)')
    p.set_defaults(func = train)

    p = sub.add_parser('infer', help = 'timestamps of one detector, or the coincidence TOF and CTR of two',
                       epilog = INFER_EXAMPLES, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', nargs = '+', required = True,
                   help = 'one checkpoint (for every detector), or one per detector')
    p.add_argument('--data', nargs = '+', required = True,
                   help = 'one (N, M) file, one (N, M, C) file, or two event-aligned (N, M) files')
    p.add_argument('--channels', nargs = '+', type = int, help = 'channels of an (N, M, C) file (one, or two for a coincidence)')
    p.add_argument('--output', default = 'predictions/timing.txt',
                   help = 'text file of the timestamps (and TOF); the histogram goes next to it as .png')
    p.add_argument('--time-step', type = float,
                   help = 'sampling step of the data in ns, for files that do not record it (.npy); it must be the '
                          'step the checkpoints were trained at')
    p.set_defaults(func = infer)

    p = sub.add_parser('config', help = 'print the default training settings (save, edit, pass with --config)')
    p.set_defaults(func = config)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, KeyError, FileNotFoundError, ImportError) as e:   # a problem with the input: its message only
        raise SystemExit(f'mltiming {args.command}: error: {e}')


if __name__ == '__main__':
    sys.exit(main())
