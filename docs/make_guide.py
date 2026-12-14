"""Build docs/mltiming_guide.pdf (usage guide).

    python -m mltiming.synthetic example_data          # the example, run once (its figures and numbers go in)
    mltiming prepare example_data/experiment.yaml && mltiming train example_data/experiment.yaml \
        && mltiming infer example_data/experiment.yaml
    python docs/make_guide.py [example_data]

Needs reportlab (pip install reportlab). Without the example run the guide is built without its figures."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from pdfstyle import P, code, bullets, table, figure, build  # noqa: E402
from reportlab.platypus import KeepTogether  # noqa: E402
from mltiming import __version__  # noqa: E402

EXAMPLE = os.path.join(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'example_data'), 'prepared')
M = lambda t: f'<font name="Mono">{t}</font>'  # noqa: E731
H = lambda text, first, style='h1': KeepTogether([P(text, style), first])  # noqa: E731  heading + what follows
S = []

S += [P('MLTiming — usage guide', 'title'),
      P(f'Timestamps for radiation-detector pulses from neural networks trained on singles: from your waveforms to '
        f'the coincidence time resolution (CTR), compared with LED and CFD on the same events. MLTiming {__version__}.',
        'subtitle')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('1. What it does', 'h1'),
      P('You record pulses of two or more detectors with a digitiser. MLTiming trains one small network per detector '
        'to give each pulse a timestamp, using only that detector\'s own pulses: no coincidences with another '
        'detector and no simulation. Each pulse and a copy of it are delayed by two known random amounts (a '
        '<i>pair</i>), and the network learns to make the difference of its two outputs equal the difference of the '
        'delays. The trained models then time the coincidences of every detector pair, and the CTR is measured on '
        'events no setting was chosen on.'),
      bullets(['<b>One experiment file.</b> Everything about a measurement is in one YAML file: the data, the energy '
               'gate, the splits and the training settings. The commands only name that file.',
               '<b>Three commands</b>: ' + M('prepare') + ' (the data → each detector\'s training singles and each '
               'pair\'s test coincidences), ' + M('train') + ' (one model per detector), ' + M('infer') +
               ' (the CTR of LED, CFD and the network).',
               '<b>Virtual or real pairs.</b> The copy is the pulse itself (virtual), or a second recording of it, '
               'e.g. the signal split through a cable (real).',
               '<b>Four networks</b>: a CNN and an MLP on the cropped waveform (' + M('CNN') + ', ' + M('MLPWAVE') +
               '), an MLP and a KAN on its moments (' + M('MLP') + ', ' + M('KAN') + '). More can be added as '
               'plug-ins.']),
      P('The method is described in <i>MLTiming: Pairwise-Constrained Learning for Improving Timing Resolution in '
        'TOF-PET</i>, IEEE Transactions on Radiation and Plasma Medical Sciences (2026), '
        'doi:10.1109/TRPMS.2026.3673922.', 'small')]
if os.path.exists(os.path.join(HERE, 'scheme.png')):
    S += [figure(os.path.join(HERE, 'scheme.png'), 0.95, 'The MLTiming scheme.')]

S += [P('2. Installation', 'h1'),
      code('''
git clone https://github.com/wjosefw/MLTiming.git
cd MLTiming
conda env create -f environment.yml          # or, in an environment of your own:
conda activate mltiming                      #   pip install -e ".[dev,notebooks]"
pip install -e ".[kan]"                      # only for KAN models (efficient-kan)
pytest                                       # self-checks, on synthetic pulses
'''),
      P('This installs the ' + M('mltiming') + ' command (also ' + M('python -m mltiming') + '); ' +
        M('mltiming &lt;command&gt; -h') + ' lists its options. A GPU speeds up training; a CPU works.')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('3. Quick start', 'h1'),
      P('No data needed: synthetic events of two detectors (0.2 ns sampling, 0.1 ns time jitter per detector, so '
        'perfect timing gives a CTR of 333 ps) and their experiment file:'),
      code('''
python -m mltiming.synthetic example_data        # events.npy and experiment.yaml
mltiming prepare example_data/experiment.yaml    # energy, gate, splits -> example_data/prepared/
mltiming train example_data/experiment.yaml      # one CNN per detector (40 epochs)
mltiming infer example_data/experiment.yaml      # the CTR table -> example_data/prepared/results.md
'''),
      P('For your own measurement, work the same way: ' + M('mltiming config > experiment.yaml') + ' writes an '
        'experiment file with every setting and what it does; fill in the required keys and run the three '
        'commands.'),
      table([['Command', 'What it does'],
             ['config', 'prints an experiment file with every setting at its default, commented'],
             ['prepare', 'each pulse\'s energy, a photopeak gate per detector, and the splits: each detector\'s '
              'training and validation singles, each detector pair\'s test coincidences → ' + M('out/') +
              ', with ' + M('energy.png') + ' and ' + M('info.json')],
             ['train', 'one model per detector on its own singles → ' +
              M('out/models/&lt;model_type&gt;_&lt;pairs&gt;_&lt;detector&gt;') + ', with its loss and validation '
              'figures in ' + M('out/models/figures/')],
             ['infer', 'LED, CFD and the network on each pair\'s test coincidences → ' + M('out/results.md') +
              ', ' + M('results.json') + ', ' + M('reference.png')],
             ['infer --data new.npy', 'times new events with the trained models and prints the CTR of every pair; ' +
              M('--output times.npz') + ' saves every detector\'s timestamps']],
            [0.25, 0.75])]

# ----------------------------------------------------------------------------------------------------------------
S += [P('4. Your data', 'h1'),
      P('One NumPy array of your digitised waveforms, ' + M('(N, M, C)') + ': N events, M samples, C channels, '
        'row <i>i</i> of every channel the same event. Save it as ' + M('.npy') + ', or ' + M('.npz') +
        ' with the array under ' + M("'data'") + '.'),
      bullets(['<b>Positive and baseline-subtracted</b>, with their raw amplitudes (the energy is their area): flip '
               'the sign and subtract each record\'s baseline before saving. ' + M('prepare') + ' refuses a channel '
               'whose pulses look negative or whose records do not start near zero.',
               '<b>Baseline at the start of each record.</b> The noise is measured on the first 40 ns, ending 8 ns '
               'before the edge (at least 10 samples). With a shorter pre-trigger, set ' + M('baseline_samples') +
               '.',
               '<b>The sampling step</b> goes in the experiment file (' + M('time_step') + ', ns). A model only times '
               'data sampled at the step it was trained at.'])]

S += [P('5. The experiment file', 'h1'),
      P(M('data') + ', ' + M('out') + ', ' + M('time_step') + ', ' + M('detectors') + ' and ' + M('pairs') + ' are required. Keys you leave '
        'out keep their defaults; a mistyped key or value stops the command before it does any work, and names it. '
        'Paths are relative to the experiment file.'),
      code('''
data: run.npy                 # the array (N, M, C)
out: prepared                 # where everything is written
time_step: 0.2                # sampling step, ns
detectors: {A: 0, B: 1}       # the channel of each detector, or {A: [0, 1], ...}: [timed, copy]
pairs: virtual                # virtual or real: how the training pairs are made

n_train: 15000                # training singles per detector
n_val: 5000                   # validation singles per detector
n_events: null                # only the first events of the array (default all)
gate: null                    # {name: [lo, hi]} in pulse area; default: the fitted photopeak
gate_fwhm: 1.0                # width of the fitted gate, in photopeak FWHM
photopeak_search: null        # {name: [lo, hi]}: where to look for the photopeak

threshold: 0.1                # crop reference: crossing of this fraction of the maximum
before_ns: null               # crop and pair delays: measured on each detector's pulses
after_ns: null                #   unless given (ns)
max_delay_ns: null
baseline_samples: null        # samples of baseline per record (short pre-trigger only)

model_type: CNN               # CNN, MLPWAVE, MLP, KAN
epochs: 750
batch_size: 32
learning_rate: 1.0e-5
seed: 42
ctr_every: null               # CTR against epoch every this many epochs (section 8)
plugins: []                   # Python files or modules that add model types or pair generators
'''),
      P('The own settings of the model types (' + M('num_neurons') + ', ' + M('moments_order') + ', ' +
        M('normalization_method') + ', ' + M('kan_architecture') + ') and of real pairs (' + M('copy_delay_ns') +
        ') go in the same file; ' + M('mltiming config') + ' lists them all.')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('6. Which channels are which detector', 'h1'),
      P(M('detectors') + ' is required and is the one place that says what the channels are: the channel of each '
        'detector, or its timed channel and recorded copy. ' + M('pairs') + ' only says how training uses them.'),
      table([['detectors', 'pairs: virtual', 'pairs: real'],
             [M('{A: 0}'), 'one detector (no test set)', 'refused: no copy'],
             [M('{A: 0, B: 1}'), 'two detectors; test A − B', 'refused: no copies'],
             [M('{A: [0, 1], B: [2, 3]}'), 'two detectors, the copies ignored; test A − B',
              'two detectors with their copies; test A − B']],
            [0.26, 0.37, 0.37]),
      P('The same prepared data serve both: ' + M('pairs') + ' can change without a new ' + M('prepare') +
        ', so virtual and real pairs are compared on the same singles and test coincidences. Changing ' +
        M('detectors') + ' needs ' + M('prepare') + ' again (' + M('train') + ' says so).')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('7. prepare: energy, gate and splits', 'h1'),
      bullets(['<b>Energy</b> is the area of the whole record (trapezoidal sum over its samples: data units × '
               'samples, not × ns). It is not calibrated: the gate only needs the photopeak.',
               '<b>The gate</b> of each detector is its photopeak (the highest-energy clear peak), fitted as a '
               'Gaussian on a linear background, ± ' + M('gate_fwhm') + ' × FWHM / 2. ' + M('photopeak_search') +
               ' says where to look; ' + M('gate') + ' sets it by hand. ' + M('out/energy.png') +
               ' shows the spectra, fits and gates.',
               '<b>The splits</b>, from coincidences only (two detectors in their gates), in time order: each '
               'detector\'s first ' + M('n_train') + ' coincidences are its training singles, the next ' +
               M('n_val') + ' its validation singles, and every coincidence after them is the test set. With more '
               'than two detectors, each pair is tested on its own coincidences.',
               '<b>The pulses</b> are divided by their maximum (a parabola through the top 5 samples). Pulses that '
               'never cross ' + M('threshold') + ' on a rising edge are dropped.',
               'A small run needs smaller ' + M('n_train') + ' and ' + M('n_val') + ': the command says so if too few '
               'coincidences are left to test on.'])]
if os.path.exists(os.path.join(EXAMPLE, 'energy.png')):
    S += [figure(os.path.join(EXAMPLE, 'energy.png'), 0.9, 'energy.png of the synthetic example: each detector\'s '
                 'spectrum, the photopeak fit (red) and the gate (blue).')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('8. train: the crop, the pairs and the network', 'h1'),
      P('The network sees a crop of each pulse around its rising edge, aligned on the ' + M('threshold') +
        ' crossing (10 % of the maximum). Timing works best when it sees only the first part of the edge. By '
        'default the crop and the pair delays are measured on each detector\'s own training pulses:'),
      table([['', 'Rule'],
             ['Start of the crop', 'a typical pulse keeps 4 samples of baseline before it leaves the noise (its '
              'edge reaches 3 baseline standard deviations)'],
             ['End of the crop', 'a typical undelayed pulse is cut where its edge reaches about 30 % of the maximum'],
             ['Pair delays', 'as long as possible while the most-delayed copy still shows the edge up to 5 % of the '
              'maximum; drawn per pair member, in whole samples']],
            [0.22, 0.78]),
      P('Training prints the window it measured. On the paper\'s LaBr<sub>3</sub> + PMT data at 0.2 ns it is 8 '
        'samples before and 5 after the crossing, with delays up to 1 ns. ' + M('before_ns') + ', ' +
        M('after_ns') + ' and ' + M('max_delay_ns') + ' fix them instead.'),
      bullets(['Each model is saved as ' + M('out/models/&lt;model_type&gt;_&lt;pairs&gt;_&lt;detector&gt;') + ' (' +
               M('.pt') + ' weights, ' + M('.json') + ' metadata: crop, time step, settings). Changing ' +
               M('model_type') + ' or ' + M('pairs') + ' and training again keeps the other models.',
               M('figures/&lt;name&gt;_loss.png') + ': training and validation loss; ' + M('_val_delays.png') +
               ' and ' + M('_val_error.png') + ': the predicted against the true delay differences of the '
               'validation pairs.',
               'With ' + M('ctr_every: 25') + ' (two detectors or more), the held-out test coincidences are timed every '
               '25 epochs and ' + M('figures/&lt;model_type&gt;_&lt;pairs&gt;_ctr_epochs.png') + ' shows the CTR against '
               'epoch, with LED and CFD once ' + M('infer') + ' has run: where training stops improving (the knee). '
               'Training itself is unchanged.'])]

# ----------------------------------------------------------------------------------------------------------------
S += [P('9. infer: the CTR table', 'h1'),
      P('Every method is scored on the same test coincidences. The LED level and the CFD fraction and delay are '
        'scanned and chosen on the even-numbered coincidences; every CTR is reported on the odd-numbered ones (the '
        'held-out half: choosing the best of many settings on the events it is reported on flatters it), and on '
        'all of them.'),
      bullets(['<b>The CTR</b> is the FWHM of a Gaussian fitted to the histogram of t<sub>a</sub> − '
               't<sub>b</sub>, centred on its peak, over ± 2.5 FWHM.',
               'A fit is reported only if half the events lie within ± FWHM of its peak; otherwise it locked on a '
               'spike (the times sit on the sampling grid, e.g. an untrained model).',
               'A CTR marked <b>*</b> is not a timing resolution: the TOF sits on the sampling grid, or the CTR is '
               'below a tenth of the sampling step (usually an undertrained model). ' + M('results.json') +
               ' says which.',
               M('reference.png') + ': the LED and CFD scans and their TOF histograms.'])]
if os.path.exists(os.path.join(EXAMPLE, 'results.json')):
    R = json.load(open(os.path.join(EXAMPLE, 'results.json')))
    rows = [['Method', 'Held-out half (ps)', 'All events (ps)']]
    for pair, r in R.items():
        for m in r['methods']:
            rows.append([m['method'], f"{m['ctr_held_out']:.1f} ± {m['err_held_out']:.1f}",
                         f"{m['ctr_all']:.1f} ± {m['err_all']:.1f}"])
    S += [P(f'On the synthetic example ({pair}, {r["coincidences"]} coincidences; perfect timing '
            'gives 333 ps):'), table(rows, [0.4, 0.3, 0.3]),
          P('Synthetic pulses all have the same shape, so the network has little to learn beyond the leading edge; '
            'real detectors are where it gains (see the paper).', 'small')]
if os.path.exists(os.path.join(EXAMPLE, 'reference.png')):
    S += [figure(os.path.join(EXAMPLE, 'reference.png'), 1.0, 'reference.png of the synthetic example: the CTR '
                 'against the LED level and CFD fraction (left), the CFD scan over fraction and delay (centre), and '
                 'the held-out TOF histograms of the chosen settings (right).')]
S += [P('New data', 'h2'),
      code('''
mltiming infer experiment.yaml --data new.npy                     # the CTR of every pair
mltiming infer experiment.yaml --data new.npy --output times.npz  # and every detector's timestamps
'''),
      P('The array is laid out as ' + M('data') + ', with no energy gate. Timestamps are in ns from the first sample, '
        'up to a constant of each model: only differences between detectors mean anything. A pulse that never '
        'crosses the threshold gets NaN.')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('10. Virtual or real pairs', 'h1'),
      P('Every training pair is a pulse and a copy of it, each delayed by its own random whole number of samples; '
        'the label is the time difference of the two. The two kinds differ only in the copy.'),
      table([['pairs', 'The copy', 'Needs'],
             ['virtual', 'the pulse itself. Both members carry the same noise, so the loss cannot see noise the '
              'network amplifies', 'one record per detector'],
             ['real', 'a second recording of the pulse (e.g. the signal split into two digitiser channels with a '
              'cable between them): its own electronic noise, a fixed delay', 'each detector as [timed, copy] '
              'channels, and ' + M('copy_delay_ns')]],
            [0.12, 0.6, 0.28]),
      code('''
data: run.npy                 # (N, M, 4): two detectors, each split by a cable
out: prepared
time_step: 0.2
detectors: {A: [0, 1], B: [2, 3]}   # [timed, copy]
pairs: real
copy_delay_ns: 1.13           # the copy arrives 1.13 ns after the timed channel
'''),
      P('Training measures the copy delay at 5, 10 and 20 % of the maximum, stores it in the checkpoint, and warns '
        'if:'),
      bullets(['it differs from ' + M('copy_delay_ns') + ' by more than 50 ps: every label would be off by the '
               'difference (channels and connectors can add their own offset; a wrong channel grouping shows here);',
               'it changes with the level by more than 20 ps: the copy\'s edge has another shape;',
               'it is a whole number of samples: both records are sampled at the same phase. A delay away from whole '
               'and half samples is better.']),
      P('Real pairs are experimental. On one <sup>22</sup>Na LaBr<sub>3</sub> data set at 0.5 ns (one seed) they '
        'removed the loss of CTR with long training that virtual pairs showed there, but timed higher on the rising '
        'edge and gave a worse CTR on clean channels.', 'small')]

# ----------------------------------------------------------------------------------------------------------------
S += [H('11. From Python', code('''
import numpy as np
from mltiming.config import Config
from mltiming.preprocessing import normalize_by_max
from mltiming.training import train_model
from mltiming.inference import time_of_flight
from mltiming.analysis import coincidence_resolution

x = normalize_by_max(np.load('run.npy').astype(np.float32))   # (N, M, 2), divided by the maximum
train, val, test = x[:15000], x[15000:20000], x[20000:]        # time order; no energy gate
for ch in (0, 1):
    train_model(train[:, :, ch], val[:, :, ch], Config(time_step=0.2, epochs=500),
                name=f'CNN_ch{ch}')

t0, t1, tof = time_of_flight(['models/CNN_ch0', 'models/CNN_ch1'], test[:, :, 0], test[:, :, 1],
                             time_step=0.2)
offset, fit = coincidence_resolution(tof)
print(f'CTR {1000 * fit.fwhm:.1f} ps')
''')),
      bullets(['<b>One shared model</b>: ' + M('train_model') + ' on the pulses of both detectors concatenated, '
               'and that one checkpoint for both in ' + M('time_of_flight') + '. On the paper\'s data it matched one '
               'model per detector (240.4 ± 1.2 against 238.7 ± 1.0 ps) in one training run.',
               M('notebooks/quickstart.ipynb') + ' goes through these steps on synthetic data, with plots of the crop '
               'and the pairs, and the LED / CFD comparison.'])]

S += [P('12. Adding a model type or a way of making pairs', 'h1'),
      P('Both are plug-ins in a Python file listed under ' + M('plugins') + ' (relative to the experiment file; '
        'module names work too). Their names are then accepted as ' + M('model_type') + ' and ' + M('pairs') +
        ', and their settings as keys of the experiment file, checked like any other.'),
      table([['To add', 'Subclass', 'Give it'],
             ['a model type', M('mltiming.models.ModelType'), M('name') + '; ' + M('features') + ' (' + M("'crop'") +
              ' or ' + M("'moments'") + '); ' + M('settings') + ' with defaults; ' + M('build(metadata)') +
              ' returning the torch module; register with ' + M('register_model')],
             ['a pair generator', M('mltiming.pairs.Pairs'), M('name') + '; ' + M('draw') + ' (and ' + M('fit') +
              ' if it measures something on the training pulses; ' + M('redraw = True') + ' for new pairs every '
              'epoch); ' + M('settings') + '; register with ' + M('register_pairs')]],
            [0.16, 0.32, 0.52]),
      code('''
plugins: [linear.py]
model_type: LINEAR        # registered by linear.py
bias: false               # one of its own settings
'''),
      P('A checkpoint records its plug-ins, relative to its own folder: keep them together when moving them. ' +
        M('src/mltiming/models.py') + ' and ' + M('pairs.py') + ' hold the built-in ones as examples.')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('13. Running times', 'h1'),
      table([['Run', 'Time'],
             ['Synthetic example, CPU: prepare (40,000 events)', 'about 2 s'],
             ['Synthetic example, CPU: train (2 detectors × 3,000 singles, 40 epochs)', 'about 35 s'],
             ['Synthetic example, CPU: infer (LED / CFD scans and the networks)', 'about 13 s'],
             ['Paper data, GPU: train one CNN (500 epochs)', '10–12 min per detector']],
            [0.7, 0.3])]

S += [H('14. Common problems',
      table([['Message or symptom', 'Cause and fix'],
             ['`pairs` / `detectors` is required', 'Add ' + M('pairs') + ' (virtual or real) and ' + M('detectors') +
              ' (the channels, section 6) to the experiment file.'],
             ['unknown config key(s): …', 'A misspelt key; the message names it and lists the known ones.'],
             ['the pulses look negative / the records do not start near zero', 'Flip the sign, subtract each '
              'record\'s baseline, and save the array again.'],
             ['no clear peak in the spectrum', 'Look at ' + M('energy.png') + ' and set ' + M('photopeak_search') +
              ' (where the peak is) or ' + M('gate') + '.'],
             ['… coincidences for n_train + n_val', 'Too few coincidences for the splits and a test set: lower ' +
              M('n_train') + ' and ' + M('n_val') + ', or use more events.'],
             ['real pairs need each detector\'s recorded copy', M('pairs: real') + ' with single-channel detectors: '
              'give ' + M('detectors') + ' as {name: [timed, copy]}.'],
             ['prepared for the detectors …', M('detectors') + ' changed: run ' + M('mltiming prepare') + ' again.'],
             ['prepared at 0.2 ns, the file says time_step …', M('time_step') + ' changed: run ' +
              M('mltiming prepare') + ' again.'],
             ['Only N pre-trigger samples before the rising edges', 'A short pre-trigger: set ' +
              M('baseline_samples') + ' to the samples of baseline at the start of each record.'],
             ['the copy delay given and the one in the data differ', 'Check ' + M('copy_delay_ns') + ', its sign '
              '(copy after timed is positive), and the channel grouping.'],
             ['A CTR marked * in results.md', 'The times sit on the sampling grid: usually too few epochs.']],
            [0.4, 0.6]))]

build(os.path.join(HERE, 'mltiming_guide.pdf'), S, 'MLTiming — usage guide', author='MLTiming')
print('wrote', os.path.join(HERE, 'mltiming_guide.pdf'))
