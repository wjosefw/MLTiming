<p align="center">
  <img src="docs/scheme.png" alt="MLTiming scheme" width="800"/>
</p>

<h1 align="center">MLTiming</h1>

<p align="center">
  Train neural networks to timestamp radiation-detector pulses using singles only.
  <br/>
  <a href="https://github.com/wjosefw/MLTiming/actions/workflows/tests.yml"><img src="https://github.com/wjosefw/MLTiming/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
  <a href="https://doi.org/10.1109/TRPMS.2026.3673922"><img src="https://img.shields.io/badge/paper-10.1109%2FTRPMS.2026.3673922-informational" alt="paper"></a>
</p>

MLTiming trains a small network to assign a timestamp to each pulse of a radiation detector, using only that detector's own pulses: no coincidences with another detector and no simulations. Each pulse is copied twice with two known random delays (a *virtual pair*), and the network is trained so that the difference of its outputs on the two copies equals the difference of the delays. If each detector is recorded twice (its signal split, for example with a cable delay), the pairs can also be *real*: the pulse and its second recording, with independent electronic noise. A trained model per detector then gives the coincidence time of flight (TOF) of any detector pair.

The method is described in ["MLTiming: Pairwise-Constrained Learning for Improving Timing Resolution in TOF-PET"](https://doi.org/10.1109/TRPMS.2026.3673922), IEEE Transactions on Radiation and Plasma Medical Sciences (2026). Four architectures are included: a CNN and an MLP on the cropped waveform (`CNN`, `MLPWAVE`), and an MLP and a KAN on its moments (`MLP`, `KAN`).

## Installation

```bash
git clone https://github.com/wjosefw/MLTiming.git
cd MLTiming
conda env create -f environment.yml     # or, in an environment of your own: pip install -e ".[dev,notebooks]"
conda activate mltiming
```

This installs the `mltiming` package and command. A GPU speeds up training but is not required. KAN models also need [efficient-kan](https://github.com/Blealtan/efficient-kan): `pip install -e ".[kan]"`.

## Try it in one minute

No data needed: synthetic events of two detectors (0.2 ns sampling, 0.1 ns time jitter per detector, so perfect timing gives a CTR of 333 ps) and their experiment file:

```bash
python -m mltiming.synthetic example_data
mltiming prepare example_data/experiment.yaml
mltiming train example_data/experiment.yaml
mltiming infer example_data/experiment.yaml
```

On a CPU it takes about half a minute (40 epochs, about 15 s per detector). `infer` prints the CTR table, also saved in `example_data/prepared/results.md`: on the held-out half, LED 340 ps, CFD 349 ps, CNN 334 ps. Synthetic pulses all have the same shape, so the network has little to learn beyond the leading edge; real detectors are where it gains (see the paper).

## Your own data

One NumPy array of your digitised waveforms, `(N, M, C)`: N events, M samples, C channels, where row *i* of every channel is the same event. The pulses must be **positive and baseline-subtracted**, with their raw amplitudes (the energy is their area): flip the sign and subtract the baseline before saving the array (`np.save('run.npy', x)`); `prepare` refuses a channel whose pulses look negative or whose records do not start near zero. Then one experiment file (`mltiming config > experiment.yaml` writes one with every setting and what it does):

```yaml
data: run.npy                 # the array: .npy, or .npz with the array under the key 'data'
out: prepared                 # where everything goes
time_step: 0.2                # sampling step, ns
detectors: {A: 0, B: 1}       # the channel of each detector; with recorded copies {A: [0, 1], B: [2, 3]}
pairs: virtual                # virtual (each pulse its own copy) or real (each pulse with its recorded copy)
n_train: 15000                # training singles per detector (default 15000)
n_val: 5000                   # validation singles per detector (default 5000)
epochs: 500                   # any training setting
```

```bash
mltiming prepare experiment.yaml
mltiming train experiment.yaml
mltiming infer experiment.yaml
```

1. **`prepare`**: each pulse's energy (the area of the whole record) and a gate on the 511 keV photopeak per detector (fitted, ±FWHM/2; `energy.png` shows the spectra and gates). Then the splits, all from coincidences (both detectors in their gates), in time order: each detector's first `n_train` coincidences are its training singles, the next `n_val` its validation singles, and every coincidence after them is the test set. A small run needs smaller `n_train` and `n_val`: the command says so if too few coincidences are left to test on.
2. **`train`**: one model per detector, on that detector's singles only, saved as `out/models/<model_type>_<pairs>_<detector>` with its loss curves and validation plots in `out/models/figures/`. Changing `model_type` or `pairs` and training again keeps the other models. With `ctr_every: 25` (two detectors or more), `train` also times the held-out test coincidences every 25 epochs and draws the CTR against epoch, `figures/<model_type>_<pairs>_ctr_epochs.png`, to see where training stops improving (the knee).
3. **`infer`**: the CTR of LED, CFD and the network on each detector pair's test coincidences, in `out/results.md`. The LED level and the CFD (fraction, delay) are chosen on the even-numbered coincidences and every CTR is reported on the odd ones (held out: choosing the best of many settings on the events it is reported on flatters it), and on all of them. More than two detectors: every pair is timed on its own coincidences.

To time new data with the trained models: `mltiming infer experiment.yaml --data new.npy` (an array laid out as `data`, no energy gate) prints the CTR of every pair, and `--output times.npz` saves every detector's timestamps (ns from the first sample, up to a constant of each model: only differences between detectors are meaningful).

Every setting is checked before a command does any work. The data keys, all optional except those marked required:

| Key | What it is |
|---|---|
| `data`, `out`, `time_step` | required: the array, the output folder (both relative to the experiment file), the sampling step (ns) |
| `pairs` | required: `virtual` (each pulse is its own copy) or `real` (a recorded copy of each pulse); see [Virtual or real pairs](#virtual-or-real-pairs). It also says what the channels are |
| `copy_delay_ns` | real pairs, required: the delay of the copy after the timed channel (ns, either sign), e.g. from the cable length; one value, or one per detector. Checked against the data when training starts |
| `detectors` | `{name: channel}` or `{name: [timed, copy]}`. Default, from `pairs`: virtual, every channel is a detector; real, the channels in twos, timed then copy ((0, 1), (2, 3), …) |
| `n_train`, `n_val` | training and validation singles per detector (15000, 5000) |
| `n_events` | use only the first events of the array (default all) |
| `gate` | `{name: [lo, hi]}` in pulse area (summed over the record's samples: data units × samples, as `out/energy.png` shows it), instead of the fitted photopeak |
| `gate_fwhm` | width of the fitted gate in photopeak FWHM (1) |
| `photopeak_search` | `{name: [lo, hi]}`: where to look for the photopeak (default the highest-energy clear peak) |
| `baseline_samples` | samples of baseline at the start of each record; only for records with a short pre-trigger (see [Training settings](#training-settings)) |

## Training settings

`mltiming config` prints every setting with what it does ([src/mltiming/default.yaml](src/mltiming/default.yaml)): the network (`model_type`: `CNN`, `MLPWAVE`, `MLP` or `KAN`), the training pairs (`pairs`), `epochs`, `learning_rate`, `seed` and the rest. Keys left out keep their defaults, and a mistyped key or value stops the command with its name.

The crop and the pair delays set how much of the rising edge the network sees, and timing works best when it sees only its first part. By default they are measured on each detector's own training pulses, from its baseline noise and its rising edge:

- **Start of the crop:** a typical pulse keeps 4 samples of baseline before it leaves the noise (the point where its edge reaches 3 baseline standard deviations).
- **End of the crop:** a typical pulse, undelayed, is cut where its edge reaches about 30 % of the maximum.
- **Delays:** as long as possible while even the most-delayed copy still shows the edge up to 5 % of the maximum (the timing level); a copy showing only baseline cannot be timed. Measured on the edge in ns, so it follows the pulse at any sampling step.

The crop stays aligned on the 10 % crossing (`threshold`). Training prints the measured window. On the paper's LaBr<sub>3</sub> + PMT data at 0.2 ns it is 8 samples before and 5 after the crossing with delays up to 1 ns, the published setting; a slower, noisier detector gets a different window (6 before, 8 after, 1.6 ns on one we tested). Set `before_ns`, `after_ns` and `max_delay_ns` to fix them instead. The baseline noise is measured on the first 40 ns of each record, ending 8 ns before the edge; for records with a shorter pre-trigger, set `baseline_samples` (the samples of baseline at the start of each record).

## More

### Python

From your own array, without the energy gate (`mltiming prepare` adds it):

```python
import numpy as np
from mltiming.config import Config
from mltiming.preprocessing import normalize_by_max
from mltiming.training import train_model
from mltiming.inference import time_of_flight
from mltiming.analysis import coincidence_resolution

x = normalize_by_max(np.load('run.npy').astype(np.float32))   # (N, M, 2), each pulse divided by its maximum
train, val, test = x[:15000], x[15000:20000], x[20000:]        # time order; row i is the same event in both
for ch in (0, 1):
    train_model(train[:, :, ch], val[:, :, ch], Config(time_step = 0.2, epochs = 500), name = f'CNN_ch{ch}')

t0, t1, tof = time_of_flight(['models/CNN_ch0', 'models/CNN_ch1'], test[:, :, 0], test[:, :, 1], time_step = 0.2)
offset, fit = coincidence_resolution(tof)
print(f'CTR {1000 * fit.fwhm:.1f} ps')
```

The [usage guide](docs/mltiming_guide.pdf) (PDF) covers every command, setting and common error. The [quickstart notebook](notebooks/quickstart.ipynb) goes through the same steps on synthetic coincidences, with plots of the crop and the virtual pairs, and compares MLTiming with leading-edge (LED) and constant-fraction (CFD) discrimination on the same test events.

### One model per detector, or one shared model

Since training uses singles only, one model can also learn from the pulses of several detectors pooled, and then times all of them (in Python: `train_model` on the pulses of both detectors concatenated, and that one checkpoint for both in `time_of_flight`). On the paper's data (<sup>22</sup>Na between two LaBr<sub>3</sub>(Ce) detectors on PMTs, 0.2 ns; CNN, 500 epochs, seed 42, delays up to 1.0 ns):

| Models | CTR (ps) | Training time |
|---|---|---|
| One per detector | 238.7 ± 1.0 | 10 + 12 min |
| One shared | 240.4 ± 1.2 | 15 min |

The two are the same within the fit errors (one seed), and the shared model takes one training run for both detectors.

### Virtual or real pairs

Every training pair is a pulse and a copy of it, each delayed by its own random whole number of samples; the label is the time difference of the two. The two kinds of pairs differ only in the copy.

With `pairs: virtual` the copy is the pulse itself: one record per detector is enough. The two members then carry the same noise, so the loss cannot see noise that the network amplifies.

With `pairs: real` the copy is a second recording of the pulse (detectors given as `[timed, copy]` channels), for example the detector signal split into two digitizer channels with a cable between them: the same pulse, its own electronic noise, and a fixed delay, so the label is exact whatever the delay. Without `detectors`, `pairs` says what the channels are: with `virtual` every channel is a detector, with `real` they go in twos, timed then copy, so an `(N, M, 2)` array is two detectors for virtual pairs and one detector with its copy for real pairs (switching `pairs` then means `mltiming prepare` again). Detectors given as `[timed, copy]` also train with virtual pairs (on the timed channel), with no new `prepare`. The copy delay is yours to give, `copy_delay_ns` (ns, copy after timed channel, one value or one per detector), for example from the cable length. Training also measures it at 5, 10 and 20 % of the maximum, stores it in the checkpoint, and warns if the data disagree with the given value by more than 50 ps (every label would be off by the difference: channels and connectors can add their own offset to the cable's), if the measured delay changes with the level by more than 20 ps (the copy's edge has another shape), or if the measured delay is a whole number of samples (both records are then sampled at the same phase; a delay away from whole and half samples is better). The window is measured on the timed channel.

For example, two detectors, each split by a cable into two digitizer channels:

```yaml
data: run.npy                 # (N, M, 4)
out: prepared
time_step: 0.2
pairs: real                   # the channels in twos, timed then copy: detectors ch0 = [0, 1], ch2 = [2, 3]
copy_delay_ns: 1.13           # the cable: the copy arrives 1.13 ns after the timed channel
```

Wired in another order, name the channels: `detectors: {A: [0, 3], B: [1, 2]}` ([timed, copy] for each). A wrong grouping does not pass silently: the copy delay measured at training then disagrees with `copy_delay_ns`, and training warns.

Real pairs are experimental. On one 22Na LaBr<sub>3</sub> data set at 0.5 ns (one seed) they removed the loss of CTR with long training that virtual pairs showed there, but they timed higher on the rising edge than virtual pairs and gave a worse CTR on clean channels.

### Adding a model type or a way of making pairs

Both are plug-ins, added without touching the package, in a Python file listed under `plugins` in the experiment file (paths relative to that file; module names work too):

- **A model type:** subclass `mltiming.models.ModelType`, give it a `name`, say what it reads (`features = 'crop'`, the cropped waveform, or `'moments'`), declare its own `settings` with their defaults, implement `build(metadata)` (the torch module), and register it with `mltiming.models.register_model`.
- **Training pairs:** subclass `mltiming.pairs.Pairs` (or `VirtualPairs`), give it a `name`, implement `draw` (and `fit` if it measures something on the training pulses; `redraw = True` draws new training pairs every epoch), declare its `settings`, and register it with `mltiming.pairs.register_pairs`.

```yaml
plugins: [linear.py]
model_type: LINEAR        # registered by linear.py
bias: false               # one of its own settings
```

The names are then accepted as `model_type` and `pairs`, their settings as config keys (checked like any other), and the settings go into the checkpoint. A setting no chosen model type or pair generator reads is ignored with a warning when it is not at its default. A checkpoint also records its plugins (relative to its own folder: keep them together when moving them), so `mltiming infer` loads a plug-in model type by itself. `mltiming/models.py` and `mltiming/pairs.py` hold the four built-in model types and the two pair generators as examples.

## Repository layout

| Path | Contents |
|---|---|
| [src/mltiming/](src/mltiming/) | the package: `preprocessing` (normalisation, crop, virtual and real pairs), `pairs` (the pair generators), `models` (the networks and model types), `training`, `inference`, `analysis` (Gaussian fits, CTR), `traditional` (LED, CFD), `data` (loading, detectors), `config` (the experiment file, plugins), `default.yaml` (every setting at its default), `prepare` (raw waveforms to singles and coincidences), `experiment` (`train` and `infer` on an experiment file), `reference` (LED / CFD), `cli`, `synthetic` (example data) |
| [notebooks/](notebooks/) | `quickstart`: training, timing and the LED / CFD comparison on synthetic data |
| [tests/](tests/) | `pytest`, on synthetic pulses |
| [docs/](docs/) | [mltiming_guide.pdf](docs/mltiming_guide.pdf), the usage guide (built by `make_guide.py`); figures |

The code exactly as published with the paper, including the notebooks that prepared the lab's full dataset (not distributed) and computed its LED / CFD reference, and the earlier approaches it compared (mean-pulse alignment, fixed-window and threshold methods), are in the git tag [`paper-2026`](https://github.com/wjosefw/MLTiming/tree/paper-2026).

## Tests

```bash
pytest
```

## Citation

If you use MLTiming, please cite the paper (GitHub's "Cite this repository" button gives it from [CITATION.cff](CITATION.cff)):

```bibtex
@article{mltiming2026,
  title   = {MLTiming: Pairwise-Constrained Learning for Improving Timing Resolution in TOF-PET},
  author  = {Avellaneda, Jos{\'e} A. and S{\'a}nchez-Tembleque, Victor and Caballero Rodr{\'i}guez, Miriam and
             Fraile, Luis M. and Ud{\'i}as, Jos{\'e} M. and Herraiz, Joaqu{\'i}n L.},
  journal = {IEEE Transactions on Radiation and Plasma Medical Sciences},
  year    = {2026},
  doi     = {10.1109/TRPMS.2026.3673922}
}
```

## License

[MIT](LICENSE)
