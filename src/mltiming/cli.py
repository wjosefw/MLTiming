"""Command line: `mltiming config / prepare / train / infer` (also `python -m mltiming ...`). Every command reads one
experiment file; `mltiming config` prints one with every setting at its default."""
import argparse
import os
import sys

EXAMPLES = """
one experiment file holds everything (`mltiming config > experiment.yaml` writes one with every default):
  mltiming prepare experiment.yaml     # the data -> each detector's training singles, each pair's test coincidences
  mltiming train experiment.yaml       # one model per detector
  mltiming infer experiment.yaml       # the CTR table: LED, CFD and the network (out/results_<model>_<pairs>.md)
  mltiming infer experiment.yaml --data new.npy --output times.npz     # time new data
"""


def config(args):
    with open(os.path.join(os.path.dirname(__file__), 'default.yaml')) as f:
        sys.stdout.write(f.read())


def prepare(args):
    from .prepare import run_prepare
    run_prepare(args.experiment)


def train(args):
    from .experiment import train as train_experiment
    train_experiment(args.experiment)


def infer(args):
    from .experiment import infer as infer_experiment
    if args.output and not args.data:
        raise ValueError('--output goes with --data (the CTR table is always saved in `out`)')
    infer_experiment(args.experiment, data=args.data, output=args.output)


def main(argv = None):
    import matplotlib
    matplotlib.use('Agg')                  # the commands only save figures
    from . import __version__
    parser = argparse.ArgumentParser(prog = 'mltiming', description = 'Train timing networks on singles and time pulses.',
                                     epilog = EXAMPLES, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', action = 'version', version = f'mltiming {__version__}')
    sub = parser.add_subparsers(dest = 'command', required = True)
    experiment = 'the experiment file (YAML; `mltiming config` prints one with every setting)'

    p = sub.add_parser('config', help = 'print an experiment file with every setting at its default')
    p.set_defaults(func = config)

    p = sub.add_parser('prepare', help = "the data -> each detector's training singles, each pair's test coincidences",
                       description = 'Energy, photopeak gate and splits of the data (positive, baseline-subtracted '
                                     'pulses); writes .npz files in `out`.')
    p.add_argument('experiment', help = experiment)
    p.set_defaults(func = prepare)

    p = sub.add_parser('train', help = 'one model per detector, on its prepared singles',
                       description = 'Trains one model per detector (out/models/<model_type>_<pairs>_<detector>).')
    p.add_argument('experiment', help = experiment)
    p.set_defaults(func = train)

    p = sub.add_parser('infer', help = 'the CTR table: LED, CFD and the network on each pair\'s test coincidences',
                       description = 'Times each detector pair\'s test coincidences with LED, CFD and the trained '
                                     'models (out/results_<model_type>_<pairs>.md); with --data, times new data instead.')
    p.add_argument('experiment', help = experiment)
    p.add_argument('--data', help = 'new raw events to time, laid out as the file\'s `data` (N, M, C), positive and '
                                    'baseline-subtracted; prints the CTR of every pair. A path from the current '
                                    'directory (unlike `data` in the file, which is from the file\'s)')
    p.add_argument('--output', help = 'with --data: save the timestamps (ns) to this .npz file, one array per detector '
                                      '(a path from the current directory)')
    p.set_defaults(func = infer)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, KeyError, FileNotFoundError, ImportError) as e:   # a problem with the input: its message only
        raise SystemExit(f'mltiming {args.command}: error: {e}')


if __name__ == '__main__':
    sys.exit(main())
