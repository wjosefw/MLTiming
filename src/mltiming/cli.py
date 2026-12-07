"""Command line: `mltiming run / prepare / reference / train / infer` (also `python -m mltiming ...`)."""
import argparse
import os
import sys
from dataclasses import replace

import numpy as np

from .config import load_config, require_time_step
from .data import check_pulses, file_time_step, load_detectors, same_time_step

SUB_SAMPLE_CTR = 0.1   # infer warns when the CTR is below this fraction of the sampling step

TRAIN_EXAMPLES = """
examples:
  # one detector per file: one model each (default name: CNN_<file name>)
  mltiming train --data detA_train.npy --val-data detA_val.npy --name CNN_detA
  # coincidence file (N, M, 2): one model per channel, or one channel only
  mltiming train --data coinc_train.npy --val-data coinc_val.npy
  mltiming train --data coinc_train.npy --val-data coinc_val.npy --channels 1
  # one model shared by both detectors (their pulses pooled)
  mltiming train --data coinc_train.npy --val-data coinc_val.npy --shared
  mltiming train --data detA_train.npy detB_train.npy --val-data detA_val.npy detB_val.npy --shared
  # real pairs: each detector recorded twice (split signal, e.g. a cable delay), (N, M, 4) file with
  # channels (0, 1) for one detector and (2, 3) for the other (timed channel, then copy); in real.yaml:
  #   pairs: real
  #   copy_delay_ns: [1.0, 1.0]     # copy after timed channel, ns, one per detector
  mltiming train --data coinc4_train.npy --val-data coinc4_val.npy --config real.yaml
  # time on channel 1 with channel 0 as its copy (the copy then comes first: a negative delay)
  mltiming train --data coinc4_train.npy --val-data coinc4_val.npy --config real.yaml --channels 1 0
"""

INFER_EXAMPLES = """
examples:
  # timestamps of one detector
  mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_detA --data detA_test.npy
  # coincidence: one (N, M, 2) file or two event-aligned (N, M) files, one checkpoint per detector
  mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_ch0 Trained_Models/CNN_ch1 --data coinc_test.npy
  mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_detA Trained_Models/CNN_detB --data detA_test.npy detB_test.npy
  # coincidence with a shared model
  mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_shared --data coinc_test.npy
  # a model trained on real pairs times one channel, like any other: pick the timed channels of an (N, M, 4) file
  mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_ch0 Trained_Models/CNN_ch2 --data coinc4_test.npy --channels 0 2
"""


def _split_validation(detectors, fraction):
    """Hold out the last `fraction` of each detector's events for validation."""
    train, val = [], []
    for d in detectors:
        n_val = max(1, int(round(fraction * len(d.pulses))))
        train.append(type(d)(d.label, d.pulses[:-n_val]))
        val.append(type(d)(d.label, d.pulses[-n_val:]))
    return train, val


def train(args):
    from .training import train_model
    cfg = load_config(args.config, model_type = args.model_type, epochs = args.epochs, seed = args.seed,
                      time_step = args.time_step)
    try:
        recorded = file_time_step(args.data + (args.val_data or []))
    except ValueError as e:
        raise SystemExit(str(e))
    if recorded is not None:
        if cfg.time_step is None:
            cfg = replace(cfg, time_step = recorded)
        elif not same_time_step(cfg.time_step, recorded):
            raise SystemExit(f'The time step given ({cfg.time_step:g} ns) is not the one the data files record '
                             f'({recorded:g} ns).')
    try:
        require_time_step(cfg)
    except ValueError as e:
        raise SystemExit(str(e))
    if args.shared and cfg.pairs == 'real':
        raise SystemExit('A shared model with real pairs is not supported yet (each detector has its own copy delay): '
                         'train one model per detector.')
    detectors = load_detectors(args.data, args.channels, cfg.pairs)
    configs = [cfg] * len(detectors)
    if cfg.pairs == 'real':
        delays = cfg.copy_delay_ns
        if delays is None:
            raise SystemExit('Real pairs need copy_delay_ns in the config: the delay of the copy after the timed '
                             'channel (ns, either sign), e.g. from the cable length; one value, or one per detector.')
        delays = list(delays) if isinstance(delays, (list, tuple)) else [delays] * len(detectors)
        if len(delays) != len(detectors):
            raise SystemExit(f'copy_delay_ns has {len(delays)} values for {len(detectors)} detector(s) '
                             f'({", ".join(d.label for d in detectors)}).')
        configs = [replace(cfg, copy_delay_ns = v) for v in delays]
    if args.val_data:
        val_detectors = load_detectors(args.val_data, args.channels, cfg.pairs)
        if [d.label for d in val_detectors] != [d.label for d in detectors]:
            # Labels follow file names for one-detector files: match by position instead
            if len(val_detectors) != len(detectors):
                raise SystemExit(f"--val-data gives {len(val_detectors)} detector(s), --data {len(detectors)}.")
            val_detectors = [type(v)(d.label, v.pulses) for d, v in zip(detectors, val_detectors)]
    else:
        print(f'No --val-data: the last {100 * args.val_fraction:.0f} % of each detector\'s events are used for validation')
        detectors, val_detectors = _split_validation(detectors, args.val_fraction)

    # Checkpoint names: --name as given for a single model; else <name or model type>_<detector> or _shared
    base = args.name or cfg.model_type
    if args.shared:
        labels = [d.label for d in detectors]
        print(f'Training one model shared by {", ".join(labels)}')
        train_model(np.concatenate([d.pulses for d in detectors]), np.concatenate([v.pulses for v in val_detectors]),
                    cfg, name = args.name or f'{base}_shared', output_dir = args.output_dir,
                    figures_dir = args.figures_dir, detectors = labels)
        return
    for d, v, c in zip(detectors, val_detectors, configs):
        name = args.name if args.name and len(detectors) == 1 else f'{base}_{d.label}'
        train_model(d.pulses, v.pulses, c, name = name, output_dir = args.output_dir,
                    figures_dir = args.figures_dir, detectors = [d.label])


def _data_time_step(args, models):
    """The data's sampling step, from the data files or --time-step; SystemExit if it is unknown, if the two
    disagree, or if a checkpoint was trained at another step."""
    from .inference import check_time_step
    try:
        recorded = file_time_step(args.data)
    except ValueError as e:
        raise SystemExit(str(e))
    if recorded is not None and args.time_step is not None and not same_time_step(recorded, args.time_step):
        raise SystemExit(f'--time-step {args.time_step:g} is not the time step the data files record ({recorded:g} ns).')
    time_step = recorded if recorded is not None else args.time_step
    trained = sorted({m[1]['time_step_ns'] for m in models})
    if time_step is None:
        raise SystemExit('The sampling step of the data is not known: give it with --time-step (ns), or record it in '
                         f".npz data files as 'time_step'. The checkpoint(s) were trained at "
                         f"{', '.join(f'{t:g}' for t in trained)} ns.")
    for path, m in zip(args.checkpoint, models):
        try:
            check_time_step(m[1], time_step)
        except ValueError as e:
            raise SystemExit(f'{path}: {e}')
    return time_step


def infer(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from .analysis import plot_coincidence
    from .inference import load_checkpoint, predict

    detectors = load_detectors(args.data, args.channels)
    if len(detectors) > 2:
        raise SystemExit(f"--data gives {len(detectors)} detectors ({', '.join(d.label for d in detectors)}): "
                         "pick one or two with --channels.")
    if len(args.checkpoint) not in (1, len(detectors)):
        raise SystemExit(f"Give one checkpoint (used for every detector) or one per detector ({len(detectors)}).")
    for d in detectors:
        check_pulses(d.pulses, d.label)
    models = [load_checkpoint(c) for c in args.checkpoint]
    models = models * len(detectors) if len(models) == 1 else models
    time_step = _data_time_step(args, models)
    figure = os.path.splitext(args.output)[0] + '.png'
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok = True)

    if len(detectors) == 1:
        times = predict(models[0], detectors[0].pulses, time_step = time_step)
        print(f'{detectors[0].label}: {len(times)} events')
        np.savetxt(args.output, times, fmt = '%.6f', header = f't_{detectors[0].label} (ns)')
        plt.figure()
        plt.hist(times, bins = args.nbins)
        plt.xlabel('Predicted time (ns)')
        plt.ylabel('Counts')
    else:
        a, b = detectors
        if len(a.pulses) != len(b.pulses):
            raise SystemExit(f"{a.label} and {b.label} have different numbers of events ({len(a.pulses)} and "
                             f"{len(b.pulses)}): coincidence needs row i of both to be the same event.")
        t0, t1 = predict(models[0], a.pulses, time_step = time_step), predict(models[1], b.pulses, time_step = time_step)
        tof = t0 - t1
        plt.figure()
        print(f'{len(tof)} coincidences, {a.label} - {b.label}')
        if not np.isfinite(tof).all():
            print(f'{(~np.isfinite(tof)).sum()} of them without a timestamp on one detector (no threshold crossing): '
                  'left out of the CTR')
        try:
            offset, fit = plot_coincidence(tof, nbins = args.nbins, label = f'TOF {a.label} - {b.label}')
            plt.xlabel(r'$\Delta t$ - offset (ns)')
            print(f'Offset (peak of the TOF distribution): {offset * 1000:.2f} ps')
            print(f'CTR (FWHM): {fit.fwhm * 1000:.2f} +/- {fit.fwhm_err * 1000:.2f} ps')
            if fit.fwhm < SUB_SAMPLE_CTR * time_step:
                print(f'Warning: a CTR below {SUB_SAMPLE_CTR:g} of the sampling step ({time_step:g} ns) usually means '
                      'times locked to the sampling grid (e.g. an undertrained model timing every event at its edge '
                      'sample), not a real resolution: check the TOF histogram.')
        except RuntimeError as e:          # no CTR: the timestamps are still saved, and their histogram
            print(f'No CTR: {e}')
            plt.hist(tof - np.median(tof), bins = args.nbins)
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


DATASET_HELP = 'the dataset YAML file (keys: python -c "import mltiming.prepare as p; help(p)")'


def main(argv = None):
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
                       description = 'Polarity, energy, photopeak gate and splits of a dataset described by one YAML '
                                     'file; writes .npz files that record their time step.')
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
    p.add_argument('--val-data', nargs = '+', help = 'validation pulses, laid out as --data')
    p.add_argument('--val-fraction', type = float, default = 0.25,
                   help = 'without --val-data, the last fraction of each detector\'s events held out (default 0.25)')
    p.add_argument('--channels', nargs = '+', type = int,
                   help = 'channels of (N, M, C) files to train on (default: all); with real pairs (pairs: real in '
                          'the config), read in pairs (timed channel, copy): default (0, 1), (2, 3), ...')
    p.add_argument('--shared', action = 'store_true', help = 'train one model on the pulses of every detector pooled')
    p.add_argument('--config', help = 'YAML file of settings (see configs/default.yaml)')
    p.add_argument('--model-type', choices = ['CNN', 'MLPWAVE', 'MLP', 'KAN'], help = 'overrides the config')
    p.add_argument('--epochs', type = int, help = 'overrides the config')
    p.add_argument('--seed', type = int, help = 'overrides the config')
    p.add_argument('--time-step', type = float, help = 'sampling step in ns; overrides the config')
    p.add_argument('--name', help = 'checkpoint name of a single or shared model (default: <model type>_<detector>, '
                                    'or <model type>_shared); with several detectors, the prefix of <name>_<detector>')
    p.add_argument('--output-dir', default = 'Trained_Models', help = 'where checkpoints are saved')
    p.add_argument('--figures-dir', default = 'figures', help = 'where loss and validation figures are saved')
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
                   help = 'sampling step of the data in ns (required unless the .npz data files record it); it must '
                          'be the step the checkpoints were trained at')
    p.add_argument('--nbins', type = int, default = 51, help = 'histogram bins')
    p.set_defaults(func = infer)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, KeyError, FileNotFoundError) as e:      # a problem with the input: its message, no traceback
        raise SystemExit(f'mltiming {args.command}: error: {e}')


if __name__ == '__main__':
    sys.exit(main())
