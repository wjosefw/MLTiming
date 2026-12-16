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
               '<b>Regular, A1 or splice pairs.</b> The copy is the pulse itself (regular, the paper\'s), or each '
               'copy also gets its own rise-time stretch and baseline noise (A1), or keeps the pulse\'s foot and takes '
               'another pulse\'s upper edge, with its own baseline noise (splice; section 10).',
               '<b>Four networks</b>: a CNN and an MLP on the cropped waveform (' + M('CNN') + ', ' + M('MLPWAVE') +
               '), an MLP and a KAN on its moments (' + M('MLP') + ', ' + M('KAN') + ').']),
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
mltiming infer example_data/experiment.yaml      # the CTR table -> example_data/prepared/results_CNN_regular.md
'''),
      P('For your own measurement, work the same way: ' + M('mltiming config > experiment.yaml') + ' writes an '
        'experiment file with every setting and what it does; fill in the required keys and run the three '
        'commands.'),
      table([['Command', 'What it does'],
             ['config', 'prints an experiment file with every setting at its default, commented'],
             ['prepare', 'each pulse\'s energy, a photopeak gate per detector, and the splits: each detector\'s '
              'training and validation singles, each detector pair\'s validation and test coincidences → ' + M('out/') +
              ', with ' + M('energy.png') + ' and ' + M('info.json')],
             ['train', 'one model per detector on its own singles → ' +
              M('out/models/&lt;model_type&gt;_&lt;pairs&gt;_&lt;detector&gt;') + ', with its crop, loss and '
              'validation figures in ' + M('out/models/figures/')],
             ['infer', 'LED, CFD and the network on each pair\'s test coincidences → ' +
              M('out/results_&lt;model_type&gt;_&lt;pairs&gt;.md') + ', ' + M('.json') + ', ' + M('.png') + ', ' +
              M('reference.png')],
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
               'whose pulses look negative or whose baseline is not at zero (its median further from zero than 3 '
               'times its noise sd); ' + M('train') + ' checks the same on the baseline it measures.',
               '<b>Baseline at the start of each record.</b> The noise is measured on the first 40 ns, ending 8 ns '
               'before the edge (at least 10 samples). How much baseline a record has depends on the dataset (its '
               'pre-trigger): usually 40 ns, but not always. With a shorter pre-trigger, set ' +
               M('baseline_samples') + '.',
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
detectors: {A: 0, B: 1}       # the channel of each detector
pairs: regular                # regular, A1 or splice: how the training pairs are made

n_train: 15000                # training coincidences
n_val: 5000                   # validation coincidences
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
epochs: 750                   # the most epochs
patience: null                # stop when the val loss has not improved for this many epochs
batch_size: 32
learning_rate: 1.0e-5
seed: 42
ctr_every: null               # CTR against epoch every this many epochs (section 8)
'''),
      P('The network settings (' + M('num_neurons') + ', ' + M('moments_order') + ', ' +
        M('normalization_method') + ', ' + M('kan_architecture') + ') go in the same file; ' + M('mltiming config') +
        ' lists them all.')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('6. Which channels are which detector', 'h1'),
      P(M('detectors') + ' is required and is the one place that says what the channels are: the channel of each '
        'detector, ' + M('{A: 0, B: 1}') + '. One detector, ' + M('{A: 0}') + ', trains but has no test set. ' +
        M('pairs') + ' only says how training uses them, so it can change without a new ' + M('prepare') +
        '. Changing ' + M('detectors') + ' needs ' + M('prepare') + ' again (' + M('train') + ' says so).')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('7. prepare: energy, gate and splits', 'h1'),
      bullets(['<b>Energy</b> is the area of the whole record (trapezoidal sum over its samples: data units × '
               'samples, not × ns). It is not calibrated: the gate only needs the photopeak.',
               '<b>The gate</b> of each detector is its photopeak (the highest-energy clear peak), fitted as a '
               'Gaussian on a linear background, ± ' + M('gate_fwhm') + ' × FWHM / 2. ' + M('photopeak_search') +
               ' says where to look; ' + M('gate') + ' sets it by hand. ' + M('out/energy.png') +
               ' shows the spectra, fits and gates.',
               '<b>The splits</b>, from coincidences only (two detectors in their gates), in time order: the first ' +
               M('n_train') + ' are the training events, the next ' + M('n_val') + ' the validation events, and every '
               'coincidence after them is the test set. Each detector\'s training and validation singles are its '
               'pulses in those events (with two detectors, all of them); each pair\'s validation and test '
               'coincidences are kept as pairs. With more than two detectors, each pair is validated and tested on '
               'its own coincidences.',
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
      P('Training prints the window it measured as before + after samples: before the edge sample (the last sample '
        'at or below the threshold before the crossing) and from it on. On the paper\'s LaBr<sub>3</sub> + PMT data '
        'at 0.2 ns it is 8 + 5 samples, with delays up to 1 ns. ' + M('before_ns') + ', ' +
        M('after_ns') + ' and ' + M('max_delay_ns') + ' fix them instead.'),
      bullets(['Each model is saved as ' + M('out/models/&lt;model_type&gt;_&lt;pairs&gt;_&lt;detector&gt;') + ' (' +
               M('.pt') + ' weights, ' + M('.json') + ' metadata: crop, time step, settings). Changing ' +
               M('model_type') + ' or ' + M('pairs') + ' and training again keeps the other models.',
               M('figures/&lt;name&gt;_crop.png') + ': the crop on the training pulses, with the samples the '
               'most-delayed pair member reads; ' + M('_loss.png') + ': training and validation loss (with patience, '
               'the kept epoch marked); ' + M('_val_delays.png') + ' and ' + M('_val_error.png') + ': the predicted '
               'against the true delay differences of the validation pairs; for A1, ' + M('_a1.png') + ': its '
               'measured settings (pivot range, where the undelayed crop ends, the rise time, noise) on the median pulse, and '
               'pairs of the first draw; for splice, ' + M('_splice.png') + ': its junction range and pairs.',
               'With ' + M('ctr_every: 25') + ' (two detectors or more), each pair\'s validation coincidences are timed '
               'every 25 epochs and ' + M('figures/&lt;model_type&gt;_&lt;pairs&gt;_ctr_epochs.png') + ' shows the CTR '
               'against epoch, with LED and CFD on the same coincidences once ' + M('infer') + ' has chosen their '
               'settings: where training stops improving (the knee). Choosing the epochs from it leaves the test set '
               'untouched; training itself is unchanged.',
               '<b>When it stops.</b> After ' + M('epochs') + ', keeping the last weights; or, with ' +
               M('patience: 100') + ', once the validation loss has not reached a new minimum for 100 epochs, keeping '
               'the weights of its lowest epoch (' + M('infer') + ' says which).',
               '<b>Training further.</b> Raise ' + M('epochs') + ' (or ' + M('patience') + ', for a run patience '
               'stopped) and run ' + M('train') + ' again: it continues from where the last run ended (' +
               M('&lt;name&gt;_state.pt') + ': optimizer, random generators, losses) and gives the model one run '
               'with those settings would. Every other setting and the prepared data must be unchanged (' +
               M('train') + ' refuses otherwise; delete the ' + M('_state.pt') + ' file to train from scratch). A run '
               'the new settings would have ended too trains again from the start.'])]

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
               'below a tenth of the sampling step (usually an undertrained model). ' + M('.json') + ' beside the table' +
               ' says which.',
               M('results_&lt;model_type&gt;_&lt;pairs&gt;.png') + ': the held-out TOF histogram of LED, CFD and the network, each with its fit; ' +
               M('reference.png') + ': the LED and CFD scans.'])]
if os.path.exists(os.path.join(EXAMPLE, 'results_CNN_regular.json')):
    R = json.load(open(os.path.join(EXAMPLE, 'results_CNN_regular.json')))
    rows = [['Method', 'Held-out half (ps)', 'All events (ps)']]
    for pair, r in R.items():
        for m in r['methods']:
            rows.append([m['method'], f"{m['ctr_held_out']:.1f} ± {m['err_held_out']:.1f}",
                         f"{m['ctr_all']:.1f} ± {m['err_all']:.1f}"])
    S += [P(f'On the synthetic example ({pair}, {r["coincidences"]} coincidences; perfect timing '
            'gives 333 ps):'), table(rows, [0.4, 0.3, 0.3]),
          P('Synthetic pulses all have the same shape, so the network has little to learn beyond the leading edge; '
            'real detectors are where it gains (see the paper).', 'small')]
if os.path.exists(os.path.join(EXAMPLE, 'results_CNN_regular.png')):
    S += [figure(os.path.join(EXAMPLE, 'results_CNN_regular.png'), 1.0, 'results_CNN_regular.png of the synthetic example: the held-out TOF '
                 'histograms of LED, CFD and the network, each with its Gaussian fit.')]
if os.path.exists(os.path.join(EXAMPLE, 'reference.png')):
    S += [figure(os.path.join(EXAMPLE, 'reference.png'), 1.0, 'reference.png of the synthetic example: the CTR '
                 'against the LED level and CFD fraction (left), the CFD scan over fraction and delay (centre), and '
                 'the held-out TOF histograms of the chosen settings (right).')]
S += [P('New data', 'h2'),
      code('''
mltiming infer experiment.yaml --data new.npy                     # the CTR of every pair
mltiming infer experiment.yaml --data new.npy --output times.npz  # and every detector's timestamps
'''),
      P('The array is laid out as ' + M('data') + ', with no energy gate; both paths are from the current directory '
        '(' + M('data') + ' and ' + M('out') + ' in the file are from the file\'s). Timestamps are in ns from the first sample, '
        'up to a constant of each model: only differences between detectors mean anything. A pulse that never '
        'crosses the threshold gets NaN.')]

# ----------------------------------------------------------------------------------------------------------------
S += [P('10. Regular, A1 or splice pairs', 'h1'),
      P('All three are virtual pairs, made from each detector\'s own singles, chosen with ' + M('pairs') + ', on the same '
        'prepared data and with the same training settings; '
        'their models are kept side by side (' + M('CNN_regular_A') + ', ' + M('CNN_A1_A') + ', ' + M('CNN_splice_A') + ').'),
      table([['pairs', 'Each pair member', 'The loss'],
             ['regular', 'the pulse itself, delayed by a random whole number of samples', 'cannot see noise the '
              'network amplifies (both members carry the same noise); trained long, the CTR can turn back up while '
              'the loss keeps falling'],
             ['A1', 'also its own rise time above a random pivot on the foot, another training pulse\'s (the label '
              'stays exact below the pivot), and its own segment of real baseline noise; new pairs every epoch',
              'charges noise jitter on the foot and rise-time error higher up, as a real coincidence does; on the data tried so far the '
              'validation loss follows the CTR, so ' + M('patience') + ' is a stopping rule'],
             ['splice', 'the pulse\'s own foot up to a random junction level, above it the upper edge of another '
              'pulse with the same slope there; its own segment of real baseline noise; new pairs every epoch',
              'the label is exact on the foot and the upper edge carries nothing about it, so the crop end matters '
              'little; noise amplification costs loss, as with A1']],
            [0.1, 0.48, 0.42]),
      P('A1 measures every setting on each detector\'s own training pulses and stores it in the checkpoint: the pivot '
        'range (3 baseline standard deviations to 5 % of the maximum, or to the noise point if that is higher, as '
        'for the delays), the rise times (each training pulse\'s from the lowest pivot to where the undelayed crop '
        'ends, about 30 %, over their median: a member is stretched by the ratio of a pulse drawn at random) and '
        'the noise segments (the 5 % noisiest baselines left out). It needs '
        'more baseline before the pulses than the crop is long.')]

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

# ----------------------------------------------------------------------------------------------------------------
S += [P('12. Running times', 'h1'),
      table([['Run', 'Time'],
             ['Synthetic example, CPU: prepare (40,000 events)', 'about 2 s'],
             ['Synthetic example, CPU: train (2 detectors × 3,000 singles, 40 epochs)', 'about 18 s'],
             ['Synthetic example, CPU: infer (LED / CFD scans and the networks)', 'about 13 s'],
             ['DRS4 data, GPU: train one CNN (15,000 singles, 1,000 epochs, A1)', 'about 8 min per detector'],
             ['DRS4 data, CPU: train one CNN (15,000 singles, 100 epochs)', 'under 2 min per detector'],
             ['DRS4 data, CPU: infer (18,000 test coincidences)', 'about 5 min, nearly all the LED / CFD reference']],
            [0.7, 0.3]),
      P(M('infer') + ' computes the LED and CFD reference again every time it runs, though it depends only on the '
        'prepared data: timing another model on the same data repeats those minutes.')]

S += [H('13. Common problems',
      table([['Message or symptom', 'Cause and fix'],
             ['`pairs` / `detectors` is required', 'Add ' + M('pairs') + ' (regular, A1 or splice) and ' + M('detectors') +
              ' (the channels, section 6) to the experiment file.'],
             ['unknown config key(s): …', 'A misspelt key; the message names it and lists the known ones.'],
             ['the pulses look negative / the baseline is not at zero', 'Flip the sign, subtract each '
              'record\'s baseline, and save the array again.'],
             ['no clear peak in the spectrum', 'Look at ' + M('energy.png') + ' and set ' + M('photopeak_search') +
              ' (where the peak is) or ' + M('gate') + '.'],
             ['… coincidences for n_train + n_val', 'Too few coincidences for the splits and a test set: lower ' +
              M('n_train') + ' and ' + M('n_val') + ', or use more events.'],
             ['prepared with other settings: …', 'A data key (or ' + M('threshold') + ') changed since ' +
              M('mltiming prepare') + ', named with both values: run it again.'],
             ['Only N pre-trigger samples before the rising edges', 'A short pre-trigger: set ' +
              M('baseline_samples') + ' to the samples of baseline at the start of each record.'],
             ['this would continue the run saved at epoch …, but these differ', 'More epochs continue a '
              'saved run (so does more patience), which needs the other settings and data unchanged: set them back, or delete the named ' +
              M('_state.pt') + ' to train from scratch.'],
             ['The baseline before the edges … is not longer than the crop', M('pairs: A1') + ' cuts its noise '
              'segments from the baseline: record more pre-trigger, or use regular pairs.'],
             ['A CTR marked * in the results table', 'The times sit on the sampling grid: usually too few epochs.']],
            [0.4, 0.6]))]

build(os.path.join(HERE, 'mltiming_guide.pdf'), S, 'MLTiming — usage guide', author='MLTiming')
print('wrote', os.path.join(HERE, 'mltiming_guide.pdf'))
